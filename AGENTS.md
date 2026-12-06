# AegisMed-4M agent guide

Graders: see the "For graders" section at the top of `README.md` for the run command, the tests and the results.
The member guide below is for the team's own coding agents.

AegisMed-4M is a multi-tenant clinical assistant for two clinics, `Clinic_A` (İstinye University Hospital) and
`Clinic_B` (Ankara Research Clinic), built as a SWE015 Introduction to LLMs team project. One clinic's data never
reaches the other clinic's answers. It combines a graph model for 30-day readmission risk, AtlasKV-inspired
knowledge-graph context, a lab-report parser, and tenant-filtered retrieval plus guarded text-to-SQL behind a
LangGraph supervisor, with a Streamlit UI. M1 builds the core; members M2–M8 each build one part their tests define.

## First: find your task

**First: ask your human which member you are (M2–M8) and read `docs/tasks/M<n>.md`.** If they already told you
("I am M3"), read that card now. The card is your whole task: goal, owned files, contract, acceptance tests, how to
run, done checklist, report section outline and deadlines. `docs/ROLES.md` maps GitHub accounts to member
numbers. M1 reads `CLAUDE.md` as well.

## Hard rules

- Change only the files `docs/OWNERSHIP.yaml` lists under your member number. The ownership check in CI fails the
  pull request for every other file it adds, changes or deletes.
- Never edit `src/core/` (the frozen contracts), the acceptance tests (`tests/acceptance/test_*.py` and
  `tests/acceptance/attack_cases.yaml`), `tests/conftest.py`, or CI (`.github/`). Your one change under
  `tests/acceptance/` is deleting your own flag file `tests/acceptance/pending/M<n>`.
- Need a new package? Name it, its version and why in your pull request description; M1 adds it to `requirements.txt`.
- Keep API keys, `.env`, model weights, files over 5 MB and real patient data out of Git. `.env` is ignored by Git,
  CI's secret scan fails a pull request that carries a key, and all patient data here is synthetic.
- No invented numbers or citations. Every measured number in docs or the report comes from a file in `eval/results/`
  written by a real run. Check every paper on arXiv or the ACL Anthology before citing it; drop any you cannot find.
- Name things honestly: the knowledge step is "AtlasKV-inspired" (AtlasKV-lite), never "AtlasKV"; claim only the
  hardware and numbers that actually ran; no invented citations.
- Write tenant literals exactly, case-sensitive, never normalised: tenants `Clinic_A` and `Clinic_B`, shared corpus
  scope `SHARED`, modes `CLOUD_NIM` and `AIRGAPPED_LOCAL`. In code take them from `src/core/constants.py`
  (`TENANTS`, `SHARED`) and `src/core/schemas.py` (`TenantID`, `Mode`).

## Setup

Python 3.12, the version CI uses. On macOS or Linux create the venv with `python3.12 -m venv .venv` and run
`.venv/bin/python` wherever these commands say `.venv/Scripts/python`.

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest --ignore=tests/security
```

Without `POSTGRES_URL` set, the integration tests show `SKIPPED`; that is expected. Optional, only when your task card asks for
Postgres, Qdrant or a model key (the card says which tests need them and how to point them at Postgres):

```bash
cp .env.example .env                  # local settings and keys; .env is never committed
docker compose up -d postgres qdrant
```

- The integration tests run once `POSTGRES_URL` is set and need `POSTGRES_OWNER_URL` as well (both values are in
  `.env`).
- Another Postgres already on port 5432 or Qdrant on 6333? Stop it, or publish ours on another host port with a
  compose override file and change the port in your `.env` URLs.
- A model key: each member gets their own free NVIDIA NIM key at https://build.nvidia.com and puts it only in their
  local `.env` (`NVIDIA_NIM_API_KEY`), never in a file Git tracks.
- The default mode is `AIRGAPPED_LOCAL`, which needs Ollama on the host: install Ollama and run `ollama pull qwen2.5:3b` before `docker compose up`. Or set `MODE=CLOUD_NIM` and your NVIDIA NIM key (`NVIDIA_NIM_API_KEY`) in `.env`.

## Workflow

1. Branch from `main` as `m<n>-<topic>`, the topic in lowercase letters, digits and hyphens, for example
   `git checkout -b m3-rag`. The ownership check reads your member number from the branch name and fails any other
   name (`M3-rag`, `m3_rag`, `patch-1`, `main`).
2. Build test-first against your acceptance tests `tests/acceptance/test_m<n>_*.py`. While your flag file
   `tests/acceptance/pending/M<n>` exists they show `XFAIL`, except a test your card says already passes; add
   `--runxfail` to see real failures and tracebacks.
3. When every one of them passes, delete your flag file. They must now show `PASSED`; a test that passes while the
   flag is still there fails the run as `XPASS(strict)`.
4. `python -m ruff check .` is clean and `python -m pytest --ignore=tests/security` is green. The security tests need
   the running stack, so they stay out of this run; CI runs them as a blocking step (M7's card says how to run them).
5. Push the branch and open a pull request to `main`. Fill every section of the template
   (`.github/pull_request_template.md`), including the pasted `pytest` output.
6. In the same pull request, add one AI usage row per tool you used to `docs/ai_usage/M<n>.md`, the same rows as
   the pull request's AI usage table.

Rules for your branch and pull request:

- Before asking for review, rebase onto the latest `main` and push: `git fetch origin`, `git rebase origin/main`,
  `git push --force-with-lease --force-if-includes`.
- Push only to your own branch, and open one pull request from it, into `main`, never another base.
- If the pull request's base was ever changed, someone other than you or M1 pushed to your branch, or a second pull
  request was opened from it into another base, the grading fails for good: push the work to a new branch
  (`m<n>-<topic>-2`) and open a new pull request.
- Never put `[skip ci]` (or another skip marker) in a commit message: ci must run on the head commit.

M1 grades the pull request with `docs/REVIEW_RUBRIC.md` and merges it at 8/10 or more with no item under 6. Push
fixes to the same branch. Only the repository owner merges into `main`.

Your report sections come in a separate pull request from the same kind of branch, `m<n>-report`, by
Sat 5 Dec 2026 12:00.

## Deadlines

- Code pull requests: **Thu 3 Dec 2026 23:59**
- Report sections: **Sat 5 Dec 2026 12:00**
- Final submission (every student submits): **Sun 6 Dec 2026 23:59**

A task not merged by its due date is built by M1 instead.

## Contracts

- `src/core/schemas.py`: the frozen data models and literal types every part builds against. Beside it in
  `src/core/`: `constants.py`, `ports.py` (interfaces), `errors.py` and `testing.py` (fakes the tests use).
- `docs/contracts/api.md`: the HTTP and SSE contract between the UI and the gateway.
- Your task card's Contract section copies the signatures you implement; keep them exactly as written.

**If a contract seems wrong, stop and open an issue labelled `contract`; do not work around it.**
