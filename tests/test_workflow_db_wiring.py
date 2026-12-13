"""Static checks that every database workflow is wired for Cloudflare D1.

Each workflow that runs Python against the database must:
  * pass the three CF_* secrets (CF_ACCOUNT_ID, CF_D1_DATABASE_ID, CF_D1_API_TOKEN)
    unconditionally on every step that runs a database script, and no DB_* secret or
    DB_BACKEND anywhere (Supabase is gone);
  * turn a DB_FAILURE (database/db_failures.py) into a red job -- either by grepping the log
    for the token, or by running the script with nothing (`|| true`, continue-on-error) that
    could hide its non-zero exit.

The Supabase maintenance workflows (db-keepalive.yml, db-backup.yml) are gone; d1-backup.yml
runs weekly on Wednesdays and queues behind the pipeline in its weekly-rankings concurrency group.

The checks read the workflow text rather than parsing YAML: pyyaml is not a dependency of the
pipeline extra, and a check that silently skips would not guard anything. Steps are split on the
step-list indentation every one of these workflows uses.
"""

import re
from pathlib import Path

import pytest

from database import db

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"

DB_WORKFLOWS = [
    "weekly-update.yml",
    "test-week-run.yml",
    "rerun-published-weeks.yml",
    "backfill-games.yml",
    "publish-playoffs-artifact.yml",
    "publish-schedule-artifact.yml",
]

# Workflows whose run step ends in `|| true` and so must grep the log for the token.
GREP_WORKFLOWS = {"weekly-update.yml", "test-week-run.yml"}

EXPECTED_ENV = {
    "CF_ACCOUNT_ID": "${{ secrets.CF_ACCOUNT_ID }}",
    "CF_D1_DATABASE_ID": "${{ secrets.CF_D1_DATABASE_ID }}",
    "CF_D1_API_TOKEN": "${{ secrets.CF_D1_API_TOKEN }}",
}

ALL_WORKFLOWS = sorted(p.name for p in WORKFLOWS.glob("*.yml"))

REMOVED_WORKFLOWS = [
    "db-keepalive.yml", "db-backup.yml", "migrate-to-d1.yml", "compare-backends.yml",
]

SUPABASE_KEYS = ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD", "DB_PORT", "DB_BACKEND")


def _src(name):
    return (WORKFLOWS / name).read_text()


def _steps(name):
    """Each step's text (from its leading `- ` at the 6-space step indent to the next one)."""
    parts = re.split(r"\n(?=      - )", _src(name))
    return [p for p in parts if p.startswith("      - ")]


def _field(step, key):
    m = re.search(rf"^\s+{re.escape(key)}: (.+)$", step, re.M)
    return m.group(1).strip() if m else None


def _db_steps(name):
    return [s for s in _steps(name) if _field(s, "CF_D1_DATABASE_ID") is not None]


def test_marker_is_the_seam_constant():
    assert db.DB_FAILURE_MARKER == "DB_FAILURE"


@pytest.mark.parametrize("name", DB_WORKFLOWS + ["d1-backup.yml"])
def test_every_db_step_passes_the_cf_secrets_unconditionally(name):
    steps = _db_steps(name)
    assert steps, f"{name} has no step receiving the CF_* secrets"
    for step in steps:
        label = _field(step, "- name") or step[:60]
        for key, value in EXPECTED_ENV.items():
            assert _field(step, key) == value, f"{name} step {label!r}: {key} must be {value!r}"


@pytest.mark.parametrize("name", DB_WORKFLOWS)
def test_every_step_running_python_on_the_db_gets_the_cf_secrets(name):
    for step in _steps(name):
        if re.search(r"uv run python (main\.py|scripts/)", step):
            assert _field(step, "CF_D1_DATABASE_ID") is not None, f"{name}: {step[:80]!r}"


@pytest.mark.parametrize("name", ALL_WORKFLOWS)
def test_no_supabase_secrets_or_backend_switch_anywhere(name):
    src = _src(name)
    for key in SUPABASE_KEYS:
        assert key not in src, f"{name} still mentions {key}"
    assert "vars.DB_BACKEND" not in src
    assert not re.search(r"supabase|postgres", src, re.I), name


@pytest.mark.parametrize("name", REMOVED_WORKFLOWS)
def test_supabase_and_migration_workflows_are_gone(name):
    assert not (WORKFLOWS / name).exists(), f"{name} should have been removed with Supabase"


def _job(src, name):
    """The text of top-level job `name` (2-space indent) up to the next job."""
    m = re.search(rf"\n  {re.escape(name)}:\n(.*?)(?=\n  [\w-]+:\n|\Z)", src, re.S)
    assert m, f"no job {name!r}"
    return m.group(1)


JOB_CONCURRENCY = "    concurrency:\n      group: weekly-rankings\n      cancel-in-progress: false\n"


def test_d1_backup_runs_weekly_on_wednesday_behind_the_pipeline():
    src = _src("d1-backup.yml")
    assert "- cron: '23 18 * * 3'" in src
    assert len(re.findall(r"- cron:", src)) == 1
    assert "workflow_dispatch:" in src
    # Job-level, shared with the pipeline, never cancelling: an export queues behind a run.
    assert not re.search(r"^concurrency:", src, re.M)
    assert "group: d1-backup" not in src
    backup = _job(src, "backup")
    assert JOB_CONCURRENCY in backup
    assert "    needs: gate\n    if: needs.gate.outputs.run == 'true'\n" in backup
    header = src[: src.index("jobs:")]
    assert "blocks every other query" in header
    assert "personal-site/scheduler" in header and "breaks the Worker" in header


def test_weekly_update_has_one_fallback_cron_and_a_job_level_group():
    src = _src("weekly-update.yml")
    assert re.findall(r"- cron: '([^']+)'", src) == ["23 15 * * 0"]
    assert not re.search(r"^concurrency:", src, re.M)
    assert "cancel-in-progress: true" not in src
    weekly = _job(src, "weekly_update")
    assert JOB_CONCURRENCY in weekly
    assert "    needs: gate\n    if: needs.gate.outputs.run == 'true'\n" in weekly
    # The expired 2026 one-offs and the gate's year check are gone.
    assert "date -u +%Y" not in src and "17 9 7 12" not in src
    header = src[: src.index("\non:")]
    assert "personal-site/scheduler" in header and "breaks the Worker" in header
    assert "11:23 UTC" in header


@pytest.mark.parametrize("name, main_job", [("weekly-update.yml", "weekly_update"),
                                            ("d1-backup.yml", "backup")])
def test_gate_and_worker_missed_jobs(name, main_job):
    src = _src(name)
    gate = _job(src, "gate")
    assert "    permissions:\n      actions: read\n" in gate
    assert "GH_TOKEN: ${{ github.token }}" in gate
    assert "worker_missed: ${{ steps.decide.outputs.worker_missed }}" in gate
    assert f"WORKFLOW_FILE: {name}" in gate
    missed = _job(src, "worker-missed")
    assert f"    needs: [gate, {main_job}]\n" in missed
    assert "    if: always() && needs.gate.outputs.worker_missed == 'true'\n" in missed
    assert "exit 1" in missed
    # Declared last, after the main job.
    assert src.index("\n  worker-missed:\n") > src.index(f"\n  {main_job}:\n")


@pytest.mark.parametrize("name", DB_WORKFLOWS)
def test_db_steps_cannot_hide_a_failing_exit(name):
    assert "continue-on-error" not in _src(name), f"{name} must not use continue-on-error"
    for step in _db_steps(name):
        if name not in GREP_WORKFLOWS:
            code = "\n".join(l for l in step.splitlines() if not l.lstrip().startswith("#"))
            assert "|| true" not in code, f"{name}: a DB step hides its exit code with `|| true`"


@pytest.mark.parametrize("name", DB_WORKFLOWS)
def test_db_failure_fails_the_job(name):
    greps = [s for s in _steps(name) if re.search(r'grep -q "DB_FAILURE" output\.log', s)]
    if name in GREP_WORKFLOWS:
        # The run step ends in `|| true`, so only a grep can see the failure.
        assert greps, f"{name} must grep output.log for DB_FAILURE"
    if greps:
        for step in greps:
            assert re.search(r"exit (1|\$failed)", step), f"{name}: the DB_FAILURE check must exit non-zero"
            if name not in GREP_WORKFLOWS:
                # Must still run when the script's own non-zero exit failed the step before it.
                assert _field(step, "if") == "always()", f"{name}: DB_FAILURE check must run if: always()"
    else:
        # No log to grep: the script's own non-zero exit is what fails the job.
        assert name == "rerun-published-weeks.yml"


def test_weekly_update_db_failure_sits_with_the_other_markers_and_not_the_deploy_hook():
    # The weekly_update job's own steps (the worker-missed job comes after it in the file).
    job = _job(_src("weekly-update.yml"), "weekly_update")
    steps = [p for p in re.split(r"\n(?=      - )", job) if p.startswith("      - ")]
    hook = next(s for s in steps if _field(s, "- name") == "Trigger personal-site rebuild")
    final = steps[-1]
    # INGEST_FAILURE does not hold back the deploy hook; DB_FAILURE mirrors that.
    assert "INGEST_FAILURE" not in hook and "DB_FAILURE" not in hook
    assert 'grep -q "DB_FAILURE" output.log' in final
    assert 'grep -q "INGEST_FAILURE" output.log' in final
    assert final.rstrip().endswith("exit $failed")


def test_weekly_update_header_explains_the_d1_database():
    src = _src("weekly-update.yml")
    header = src[: src.index("on:")]
    assert "D1" in header and "CF_D1_API_TOKEN" in header and "DB_BACKEND" not in header


def test_test_week_run_no_longer_mentions_a_staging_table_as_live():
    src = _src("test-week-run.yml")
    assert "rankings_test` instead" not in src
    assert "--staging" in src


def test_rerun_undo_points_at_the_scripts_undo_line():
    src = _src("rerun-published-weeks.yml")
    script = (REPO / "scripts" / "rerun_published_weeks.py").read_text()
    assert "UNDO POINT (D1)" in script
    assert "UNDO POINT (D1)" in src
    assert "ratings_pre_2026_retune" not in src
    assert "D1 Time Travel only" in src


# ---------------------------------------------------------------------------
# backfill-games.yml's manual-rows mode (scripts/manual_games.py)
# ---------------------------------------------------------------------------
def _run_block(step):
    """The step's `run: |` body, dedented."""
    lines = step.split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == "run: |") + 1
    indent = len(lines[start]) - len(lines[start].lstrip())
    body = []
    for line in lines[start:]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    return "\n".join(body)


def _run_backfill_step(tmp_path, **env):
    """Run the "Run backfill" step's shell with a fake `uv` that records its arguments."""
    import os
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    step = next(s for s in _steps("backfill-games.yml") if _field(s, "- name") == "Run backfill")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "calls.txt"
    (fake_bin / "uv").write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{calls}"\necho fake-run-ok\n')
    (fake_bin / "uv").chmod(0o755)
    full_env = {"PATH": f"{fake_bin}:{os.environ['PATH']}", "SEASON": "2026", "WEEK": "",
                "SEASON_TYPE": "regular", "APPLY": "false", "MANUAL_FILE": "", "MANUAL_REMOVE": "false", **env}
    result = subprocess.run([bash, "-e", "-c", _run_block(step)], cwd=tmp_path, env=full_env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return calls.read_text().strip().splitlines()


def test_backfill_workflow_declares_the_manual_inputs():
    src = _src("backfill-games.yml")
    assert re.search(r"\n      manual_file:\n(        .+\n)*        type: string\n        default: ''", src)
    assert re.search(r"\n      manual_remove:\n(        .+\n)*        type: boolean\n        default: false", src)
    step = next(s for s in _steps("backfill-games.yml") if _field(s, "- name") == "Run backfill")
    # dispatch inputs reach the shell only through env, never interpolated into the script
    assert _field(step, "MANUAL_FILE") == "${{ github.event.inputs.manual_file }}"
    assert _field(step, "MANUAL_REMOVE") == "${{ github.event.inputs.manual_remove }}"
    assert "${{" not in _run_block(step)


@pytest.mark.parametrize("env, expected", [
    ({}, "run python scripts/backfill_games.py --season 2026 --season-type regular"),
    ({"APPLY": "true", "WEEK": "16", "SEASON_TYPE": "postseason"},
     "run python scripts/backfill_games.py --season 2026 --season-type postseason --apply --week 16"),
    ({"MANUAL_FILE": "database/manual_games/2026_cfp.json"},
     "run python scripts/manual_games.py --file database/manual_games/2026_cfp.json"),
    ({"MANUAL_FILE": "database/manual_games/2026_cfp.json", "APPLY": "true"},
     "run python scripts/manual_games.py --file database/manual_games/2026_cfp.json --apply"),
    ({"MANUAL_FILE": "database/manual_games/2026_cfp.json", "APPLY": "true", "MANUAL_REMOVE": "true"},
     "run python scripts/manual_games.py --file database/manual_games/2026_cfp.json --apply --remove"),
])
def test_backfill_workflow_runs_exactly_one_script(tmp_path, env, expected):
    assert _run_backfill_step(tmp_path, **env) == [expected]


def test_backfill_workflow_confirms_the_manual_markers_the_script_prints():
    import importlib.util

    spec = importlib.util.spec_from_file_location("manual_games", REPO / "scripts" / "manual_games.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    step = next(s for s in _steps("backfill-games.yml") if _field(s, "- name") == "Fail job unless the apply confirmed")
    for marker in ("BACKFILL_APPLIED", module.APPLIED_MARKER, module.REMOVED_MARKER):
        assert f'MARKER="{marker}"' in step
