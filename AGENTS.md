# AGENTS.md

This file is the high-level entry point for local agent context in `cfb-rankings`.

It should help future work stay aligned with the repo's actual role and the relationship to `personal-site`, which is now the live public presentation layer.

## Purpose

`cfb-rankings` is the pipeline and modeling repo for the college football rankings project.

At a high level, this repo should:

- ingest source data from CollegeFootballData
- maintain the ranking model and supporting data-processing logic
- write durable ranking outputs for publication
- support repeatable scheduled and manual runs
- remain the source of truth for modeling behavior and pipeline operations

This repo is not intended to become the long-term public website surface.

## Current State

- the Streamlit app has been retired: `frontend/streamlit_app.py` is deleted and the deployed Streamlit Cloud app has been taken down
- the public-facing rankings experience now lives in `personal-site`, which reads published ranking artifacts from Cloudflare R2 (it does not query this repo's database directly)
- scheduled and manual GitHub Actions runs exist under `.github/workflows/`
- scheduling: a Cloudflare Worker in `personal-site/scheduler` is the primary scheduler. At 11:23 UTC it starts `weekly-update.yml` (Sundays, and daily Dec 14, 2026 - Jan 26, 2027 for bowl season) and `d1-backup.yml` (Wednesdays) via `workflow_dispatch`. Each workflow keeps one late fallback cron (`weekly-update.yml` Sundays 15:23 UTC, `d1-backup.yml` Wednesdays 18:23 UTC) whose `gate` job skips the firing when a `workflow_dispatch` run succeeded since that day's 11:23 UTC slot; otherwise the fallback does the work and a final `worker-missed` job fails on purpose so GitHub emails the owner. The Worker calls these workflows by file name: renaming either breaks it
- the model and pipeline are already cleanly separated from the website repo
- Cloudflare D1 is this repo's internal operational database (ingestion + model execution); it is not read by any public-facing surface. See **Database** below

## Database

The operational database is Cloudflare D1 (SQLite), on the Free plan.

- schema: `database/schema/d1.sql` is the single source of truth (tables, the `rankings_games` and `schedule_grid` views, and notes on what each table means). A schema change is an edit there, applied to D1 with `wrangler d1 execute <database> --remote --file=database/schema/d1.sql` before the code that needs it merges
- access: every read and write goes through `database/db.py` (`read_df`, `execute`, `upsert`, `replace_rows`, `check_columns`), which talks to D1's REST API via `database/d1_client.py`. Tests run against `LocalSQLiteBackend`, an in-process SQLite with the same schema (`tests/conftest.py` installs one for every test)
- credentials: the GitHub Actions secrets `CF_ACCOUNT_ID`, `CF_D1_DATABASE_ID` and `CF_D1_API_TOKEN`, passed to every workflow step that touches the database (locally, the same names in `.env`)
- failures: any database error ends an entry point with a `DB_FAILURE` line and a non-zero exit (`database/db_failures.py`); the workflows grep for it and turn the job red
- quirk: D1 binds every JSON number parameter as REAL, so `database/db.py` sends a number bound to a TEXT column (e.g. `teams.zip`, `games.playoff_bracket_slot`) as text; otherwise it would be stored as `'30332.0'`
- limits: the Free plan has hard daily limits of 100k rows written and 5M rows read (reset 00:00 UTC). Every index entry counts as a row written, so keep indexes minimal, and prefer targeted reads over full-table scans
- backups: `.github/workflows/d1-backup.yml` exports the database weekly (Wednesdays; see **Scheduling** below). An export blocks other queries while it runs, so its job shares the pipeline's `weekly-rankings` concurrency group (cancel-in-progress false) and queues behind a pipeline run instead of overlapping it. It writes to R2 at `backups/d1/<YYYY-MM-DD>.sql`, keeping the newest 26 (`scripts/backup_d1.py`). Restore one into an empty database with `wrangler d1 execute <database> --remote --file=<date>.sql`
- undo: D1 Time Travel keeps 7 days of point-in-time history. `wrangler d1 time-travel restore <database> --timestamp=<UTC timestamp>` rewinds the WHOLE database to that moment (every later write is reverted too); `scripts/rerun_published_weeks.py` prints the exact command before its first write

## Long-Term Vision

The primary long-term product direction is:

- ~~migrate the public rankings experience from the Streamlit app to `personal-site`~~ -- **done**: the Streamlit app is retired and `personal-site` is live, reading real ranking artifacts from R2
- keep `cfb-rankings` focused on pipeline, model, artifact generation, and publishing
- let `personal-site` become the stable public presentation layer for rankings, methodology, and project context

The intended architecture direction is static-first:

- `cfb-rankings` computes rankings
- `cfb-rankings` publishes stable output artifacts
- `personal-site` consumes those artifacts and renders the public rankings page

This is preferred over tightly coupling the website to the database at request time.

## Relationship To `personal-site`

`personal-site` should be treated as the permanent public home for this project.

Repo boundary:

- `cfb-rankings`: data ingestion, modeling, pipeline execution, artifact publishing, operational workflows
- `personal-site`: page design, copy, methodology presentation, rankings display, public routing

Migration work should strengthen this boundary rather than blur it.

Do not move model logic or heavy pipeline behavior into `personal-site` just to speed up the migration.

## Preferred Publishing Direction

Public rankings should ultimately be delivered as durable artifacts rather than by having the website directly query the operational database.

Likely options to evaluate:

- static JSON artifacts committed or published for site consumption
- Cloudflare-friendly artifact storage aligned with the eventual site deployment path

**Resolved**: Cloudflare R2 was chosen. `artifacts/r2.py` publishes a JSON ranking artifact per season/week after each pipeline run, and `personal-site` consumes it directly -- the database is not in the public read path.

Current bias:

- prefer static artifact delivery for the website
- avoid making the public page dependent on live DB availability
- keep the website resilient even when pipeline infrastructure is idle between season runs

## Near-Term Priorities

1. ~~define the migration architecture from Streamlit to `personal-site`~~ -- **done**
2. ~~decide the ranking artifact format and publishing location~~ -- **done**: R2, see `artifacts/r2.py`
3. simplify or restructure GitHub Actions around artifact production and publishing
4. ~~replace the current Streamlit-centric public experience with a stronger page in `personal-site`~~ -- **done**: `personal-site` is live
5. keep the methodology accurate as model behavior evolves

## Constraints And Preferences

- preserve this repo as the source of truth for the model and pipeline
- prefer stable static publication over dynamic runtime coupling
- keep operational complexity proportional to the scale of the project
- make in-season updates reliable and easy to inspect
- favor incremental migration over a one-shot rewrite
- keep design-heavy UI work in `personal-site`, not here

## Known Open Questions

- ~~what exact artifact shape should be published for the site~~ -- **resolved**: `{season, week, generated_at_utc, rankings:[{rank, team, conference, record, rating, delta}]}`, see `artifacts/r2.py`
- ~~where should artifacts live long-term~~ -- **resolved**: Cloudflare R2
- should the pipeline still write to database tables once the site no longer depends on them -- still yes for now: D1 is the operational DB the pipeline/model run against; only the public read path moved off it
- how much historical season/week browsing should the public site support at launch -- open
- ~~whether GitHub Actions should publish directly into `personal-site`, to shared storage, or to both~~ -- **resolved**: shared storage (R2), not committed into `personal-site`

## Guidance For Future Agents

- the public rankings page is served from `personal-site`, reading published R2 artifacts -- this repo has no frontend of its own anymore
- when making pipeline changes, consider whether they improve artifact publishing and operational clarity
- when making changes that affect published artifacts, prefer decisions that reduce coupling to the public site (schema changes are a cross-repo concern)
- if planning further site-facing work, coordinate with the local context already defined in `../personal-site/AGENTS.md` and `../personal-site/agent-context/pages/cfb-rankings.md`

## Suggested Workflow

For substantial migration work, prefer the shared workflow in `.agents/` (git subtree). Read
`.agents/AGENTS.md` first, then invoke it with `/work` — a single orchestrator that handles
discovery, planning, execution, and verification internally, not separate phase commands.

Feature planning artifacts are scratch state, not deliverables: `$work` writes them under
`docs/<feature>/` while a feature is in flight and deletes that directory before the PR merges.
Nothing in the tree should cite one, since it will not survive -- put anything worth keeping in
the code it describes.

Use this file for stable repo-level direction, not for detailed feature plans.
