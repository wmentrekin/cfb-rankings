"""Static checks that every database workflow is wired for Cloudflare D1.

Each workflow that runs Python against the database must:
  * pass the three CF_* secrets (CF_ACCOUNT_ID, CF_D1_DATABASE_ID, CF_D1_API_TOKEN)
    unconditionally on every step that runs a database script, and no DB_* secret or
    DB_BACKEND anywhere (Supabase is gone);
  * turn a DB_FAILURE (database/db_failures.py) into a red job -- either by grepping the log
    for the token, or by running the script with nothing (`|| true`, continue-on-error) that
    could hide its non-zero exit.

The Supabase maintenance workflows (db-keepalive.yml, db-backup.yml) are gone; d1-backup.yml
runs weekly mid-week in its own concurrency group.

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


def test_d1_backup_runs_weekly_on_wednesday_in_its_own_group():
    src = _src("d1-backup.yml")
    assert "- cron: '17 13 * * 3'" in src
    assert len(re.findall(r"- cron:", src)) == 1
    assert "workflow_dispatch:" in src
    assert re.search(r"concurrency:\n  group: d1-backup\n  cancel-in-progress: false", src)
    assert "group: weekly-rankings" not in src
    # The reason it is mid-week must stay next to the schedule.
    header = src[: src.index("jobs:")]
    assert "blocks every other query" in header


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
