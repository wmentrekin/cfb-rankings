"""The fallback crons' `gate` job, run for real with bash against a fake `gh` and a fixed clock.

A Cloudflare Worker (personal-site/scheduler) starts weekly-update.yml and d1-backup.yml with
workflow_dispatch at 11:23 UTC. Each workflow keeps one late fallback cron whose gate skips the
firing when a workflow_dispatch run succeeded since the most recent 11:23 UTC slot, and otherwise
runs (also on any API error) and flags `worker_missed`. These tests take the gate step's shell
straight out of the workflow file, so they test what GitHub runs.
"""

import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(
    BASH is None or subprocess.run(["date", "-u", "-d", "@0", "+%F"], capture_output=True).returncode != 0,
    reason="needs bash and GNU date",
)


def _gate_script(workflow):
    """The gate step's `run: |` body, dedented; its last line is the `decide` call."""
    src = (WORKFLOWS / workflow).read_text()
    lines = src.split("\n")
    start = lines.index("      - name: Decide whether to run")
    start = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |") + 1
    indent = len(lines[start]) - len(lines[start].lstrip())
    body = []
    for line in lines[start:]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    script = "\n".join(body).rstrip()
    assert script.endswith("\ndecide"), "the gate step must end by calling decide"
    assert "${{" not in script, "workflow expressions reach the gate only through env"
    return script


def _functions_only(workflow):
    return _gate_script(workflow)[: -len("decide")]


def _fake_gh(tmp_path, body):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    gh = fake_bin / "gh"
    gh.write_text("#!/bin/sh\n" f'printf "%s\\n" "$*" >> "{tmp_path}/gh-calls.txt"\n' + body + "\n")
    gh.chmod(0o755)
    return fake_bin


def _run_gate(tmp_path, workflow, now, gh_body, event="schedule"):
    fake_bin = _fake_gh(tmp_path, gh_body)
    out = tmp_path / "github_output"
    out.write_text("")
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "EVENT_NAME": event,
        "REPO": "owner/repo",
        "WORKFLOW_FILE": workflow,
        "GITHUB_OUTPUT": str(out),
        "NOW_OVERRIDE": now,
        "GH_TOKEN": "dummy",
    }
    result = subprocess.run([BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", _gate_script(workflow)], env=env,
                            capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    outputs = dict(l.split("=", 1) for l in out.read_text().splitlines() if l)
    calls_file = tmp_path / "gh-calls.txt"
    calls = calls_file.read_text().splitlines() if calls_file.exists() else []
    return outputs, result.stdout, calls


def _slot(workflow, now):
    epoch = int(datetime.fromisoformat(now.replace("Z", "+00:00")).timestamp())
    result = subprocess.run([BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", _functions_only(workflow) + f"\nslot {epoch}"],
                            capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------
BOTH = ["weekly-update.yml", "d1-backup.yml"]
# A fallback firing time for each: Sunday 15:23 and Wednesday 18:23 UTC, outside the bowl window.
FIRING = {"weekly-update.yml": ("2027-02-07T15:23:00Z", "2027-02-07T11:23:00Z"),
          "d1-backup.yml": ("2027-02-10T18:23:00Z", "2027-02-10T11:23:00Z")}


@pytest.mark.parametrize("workflow", BOTH)
def test_success_since_the_slot_skips(tmp_path, workflow):
    now, slot = FIRING[workflow]
    outputs, stdout, calls = _run_gate(tmp_path, workflow, now, "echo 1")
    assert outputs == {"run": "false", "worker_missed": "false"}
    assert "skipping" in stdout and "::warning::" not in stdout
    assert calls == [
        f"api repos/owner/repo/actions/workflows/{workflow}/runs?event=workflow_dispatch"
        f"&status=success&created=%3E%3D{slot}&per_page=1 --jq .total_count"
    ]


@pytest.mark.parametrize("workflow", BOTH)
def test_no_success_since_the_slot_runs_and_flags_the_worker(tmp_path, workflow):
    # A success BEFORE the slot is excluded by the created>= filter, so GitHub returns 0.
    now, slot = FIRING[workflow]
    outputs, stdout, _ = _run_gate(tmp_path, workflow, now, "echo 0")
    assert outputs == {"run": "true", "worker_missed": "true"}
    assert f"::warning::No Worker run found since {slot}" in stdout


@pytest.mark.parametrize("workflow", BOTH)
@pytest.mark.parametrize("gh_body", [
    "echo 'HTTP 502: Bad Gateway' >&2; exit 1",  # API error
    "echo ''",                                   # empty answer
    "echo 'null'",                               # unexpected shape
])
def test_api_errors_fail_open(tmp_path, workflow, gh_body):
    now, slot = FIRING[workflow]
    outputs, stdout, _ = _run_gate(tmp_path, workflow, now, gh_body)
    assert outputs == {"run": "true", "worker_missed": "true"}
    assert f"::warning::No Worker run found since {slot}" in stdout


@pytest.mark.parametrize("workflow", BOTH)
@pytest.mark.parametrize("event", ["workflow_dispatch", "push"])
def test_non_schedule_events_always_run_without_asking_github(tmp_path, workflow, event):
    outputs, _, calls = _run_gate(tmp_path, workflow, FIRING[workflow][0], "exit 1", event=event)
    assert outputs == {"run": "true", "worker_missed": "false"}
    assert calls == []


# ---------------------------------------------------------------------------
# Slot computation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("now, expected", [
    # Outside the bowl window: the most recent Sunday 11:23 at or before now.
    ("2027-02-07T15:23:00Z", "2027-02-07T11:23:00Z"),  # Sunday, the fallback's own time
    ("2027-02-07T11:23:00Z", "2027-02-07T11:23:00Z"),  # Sunday, exactly the slot
    ("2027-02-07T11:22:59Z", "2027-01-31T11:23:00Z"),  # Sunday before 11:23 -> last week's
    ("2027-02-08T00:00:00Z", "2027-02-07T11:23:00Z"),  # Monday
    ("2027-02-09T12:00:00Z", "2027-02-07T11:23:00Z"),  # Tuesday
    ("2027-02-10T12:00:00Z", "2027-02-07T11:23:00Z"),  # Wednesday
    ("2027-02-11T12:00:00Z", "2027-02-07T11:23:00Z"),  # Thursday
    ("2027-02-12T12:00:00Z", "2027-02-07T11:23:00Z"),  # Friday
    ("2027-02-13T23:59:59Z", "2027-02-07T11:23:00Z"),  # Saturday
    # Bowl window edges (Dec 14, 2026 - Jan 26, 2027 by UTC date): every day's 11:23.
    ("2026-12-13T15:23:00Z", "2026-12-13T11:23:00Z"),  # Sunday before the window
    ("2026-12-13T11:00:00Z", "2026-12-06T11:23:00Z"),  # ... before 11:23: the previous Sunday
    ("2026-12-14T11:22:00Z", "2026-12-13T11:23:00Z"),  # first window day, before 11:23
    ("2026-12-14T11:23:00Z", "2026-12-14T11:23:00Z"),  # first window day, at 11:23
    ("2026-12-16T18:00:00Z", "2026-12-16T11:23:00Z"),  # a window Wednesday
    ("2026-12-20T15:23:00Z", "2026-12-20T11:23:00Z"),  # a window Sunday
    ("2027-01-01T00:00:00Z", "2026-12-31T11:23:00Z"),  # across the year boundary
    ("2027-01-26T11:22:00Z", "2027-01-25T11:23:00Z"),  # last window day, before 11:23
    ("2027-01-26T23:59:59Z", "2027-01-26T11:23:00Z"),  # last window day, late
    ("2027-01-27T12:00:00Z", "2027-01-24T11:23:00Z"),  # day after: weekly again (Sunday)
    ("2027-01-31T15:23:00Z", "2027-01-31T11:23:00Z"),  # first Sunday after the window
])
def test_weekly_update_slot(now, expected):
    assert _slot("weekly-update.yml", now) == expected


@pytest.mark.parametrize("now, expected", [
    ("2027-02-10T18:23:00Z", "2027-02-10T11:23:00Z"),  # Wednesday, the fallback's own time
    ("2027-02-10T11:23:00Z", "2027-02-10T11:23:00Z"),  # Wednesday, exactly the slot
    ("2027-02-10T11:22:59Z", "2027-02-03T11:23:00Z"),  # Wednesday before 11:23 -> last week's
    ("2027-02-11T12:00:00Z", "2027-02-10T11:23:00Z"),  # Thursday
    ("2027-02-12T12:00:00Z", "2027-02-10T11:23:00Z"),  # Friday
    ("2027-02-13T12:00:00Z", "2027-02-10T11:23:00Z"),  # Saturday
    ("2027-02-14T12:00:00Z", "2027-02-10T11:23:00Z"),  # Sunday
    ("2027-02-15T12:00:00Z", "2027-02-10T11:23:00Z"),  # Monday
    ("2027-02-16T23:59:59Z", "2027-02-10T11:23:00Z"),  # Tuesday
    # No bowl window for the backup: weekly Wednesdays all season.
    ("2026-12-16T18:23:00Z", "2026-12-16T11:23:00Z"),
    ("2026-12-18T12:00:00Z", "2026-12-16T11:23:00Z"),
    ("2026-12-31T12:00:00Z", "2026-12-30T11:23:00Z"),
])
def test_d1_backup_slot(now, expected):
    assert _slot("d1-backup.yml", now) == expected


@pytest.mark.parametrize("workflow", BOTH)
def test_slot_is_always_at_or_before_now_and_on_11_23(workflow):
    # Every hour from Dec 4 to Dec 25, 2026, across the bowl window's start.
    script = _functions_only(workflow) + (
        "\nfor t in $(seq 1796342400 3600 1798156800); do printf '%s %s\\n' \"$t\" \"$(slot \"$t\")\"; done"
    )
    result = subprocess.run([BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", script], capture_output=True, text=True,
                            env={"PATH": os.environ["PATH"]})
    assert result.returncode == 0, result.stderr
    for line in result.stdout.splitlines():
        t, slot = line.split()
        s = datetime.fromisoformat(slot.replace("Z", "+00:00"))
        assert s.timestamp() <= int(t) < s.timestamp() + 8 * 86400
        assert (s.hour, s.minute, s.second) == (11, 23, 0)
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT11:23:00Z", slot)
