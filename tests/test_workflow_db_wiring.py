"""Static checks that every database workflow is wired for the D1 migration (plan T5, R1).

Each workflow that runs Python against the database must:
  * pass DB_BACKEND from the repository variable (default postgres) and the three CF_* secrets
    on every step that already receives the DB_* secrets, so the cutover is a variable flip
    (CF_D1_API_TOKEN only while DB_BACKEND is d1);
  * turn a DB_FAILURE (database/db_failures.py) into a red job -- either by grepping the log
    for the token, or by running the script with nothing (`|| true`, continue-on-error) that
    could hide its non-zero exit.

db-keepalive.yml and db-backup.yml stay as they are until Supabase is removed.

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
    "DB_BACKEND": "${{ vars.DB_BACKEND || 'postgres' }}",
    "CF_ACCOUNT_ID": "${{ secrets.CF_ACCOUNT_ID }}",
    "CF_D1_DATABASE_ID": "${{ secrets.CF_D1_DATABASE_ID }}",
    # The token only reaches the job when D1 is the selected backend.
    "CF_D1_API_TOKEN": "${{ vars.DB_BACKEND == 'd1' && secrets.CF_D1_API_TOKEN || '' }}",
}

# Workflows that always talk to D1 and so pass the token unconditionally.
ALWAYS_D1_WORKFLOWS = ["migrate-to-d1.yml", "d1-backup.yml"]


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
    return [s for s in _steps(name) if _field(s, "DB_HOST") is not None]


def test_marker_is_the_seam_constant():
    assert db.DB_FAILURE_MARKER == "DB_FAILURE"


@pytest.mark.parametrize("name", DB_WORKFLOWS)
def test_every_db_step_passes_backend_and_cf_secrets(name):
    steps = _db_steps(name)
    assert steps, f"{name} has no step receiving the DB_* secrets"
    for step in steps:
        label = _field(step, "- name") or step[:60]
        for key, value in EXPECTED_ENV.items():
            assert _field(step, key) == value, f"{name} step {label!r}: {key} must be {value!r}"
        # Supabase secrets are kept until Supabase is removed (rollback path).
        for key in ("DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD", "DB_PORT"):
            assert _field(step, key) is not None, f"{name} step {label!r} dropped {key}"


@pytest.mark.parametrize("name", DB_WORKFLOWS)
def test_d1_token_is_never_passed_unconditionally(name):
    assert "${{ secrets.CF_D1_API_TOKEN }}" not in _src(name), name


@pytest.mark.parametrize("name", ALWAYS_D1_WORKFLOWS)
def test_always_d1_workflows_pass_the_token_unconditionally(name):
    assert "CF_D1_API_TOKEN: ${{ secrets.CF_D1_API_TOKEN }}" in _src(name), name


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
    steps = _steps("weekly-update.yml")
    hook = next(s for s in steps if _field(s, "- name") == "Trigger personal-site rebuild")
    final = steps[-1]
    # INGEST_FAILURE does not hold back the deploy hook; DB_FAILURE mirrors that.
    assert "INGEST_FAILURE" not in hook and "DB_FAILURE" not in hook
    assert 'grep -q "DB_FAILURE" output.log' in final
    assert 'grep -q "INGEST_FAILURE" output.log' in final
    assert final.rstrip().endswith("exit $failed")


def test_weekly_update_header_explains_db_backend():
    src = _src("weekly-update.yml")
    header = src[: src.index("on:")]
    assert "DB_BACKEND" in header and "d1" in header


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


@pytest.mark.parametrize("name", ["db-keepalive.yml", "db-backup.yml"])
def test_supabase_maintenance_workflows_still_present(name):
    assert (WORKFLOWS / name).is_file(), f"{name} must be kept until Supabase is removed"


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
