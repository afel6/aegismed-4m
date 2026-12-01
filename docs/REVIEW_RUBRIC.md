# Pull request review rubric

M1 grades every pull request from a member branch (`m<n>-<topic>`) against the items below before merging it.

## Grade

- Each item scores 0–10. An item that does not apply is left out: item 3 when the pull request changes no code and
  no pending flag (a report-section or docs-only pull request), item 7 when it changes no report section.
- The grade of the pull request is the mean of the scored items, 0–10.
- **Merge at a grade of 8 or more with no item under 6.** Otherwise M1 lists what to fix, and the member pushes the
  fixes to the same branch for another review.

## Items

A pull request passes only if every item holds: an item that does not hold scores under 6, which blocks the merge on
its own.

| # | Item | What M1 checks |
|---|------|----------------|
| 1 | CI green | The `ci` check (lint, tests, secret scan) and the `ownership` check passed on the last commit. |
| 2 | Contract signatures unchanged | The functions and classes of the task card's Contract section keep their names, parameters, types and return types; `src/core/` is untouched. |
| 3 | Acceptance tests pass with the flag deleted | The pull request deletes `tests/acceptance/pending/M<n>`, and the pasted `pytest` output shows the member's acceptance tests `PASSED`. |
| 4 | No secrets, weights or large files | No API keys, `.env`, model weights, files over 5 MB or real patient data. |
| 5 | Code readable | Names say what the code does, functions are under 50 lines, and errors are raised or handled explicitly, never silenced. |
| 6 | AI usage row present | The pull request's AI usage table has a row (Tool, What for, Part, Member, How checked) for each tool used, and `docs/ai_usage/M<n>.md` has the same rows. |
| 7 | Report section has no unmeasured numbers | Every measured number (a score, rate, accuracy, time or count of results) in a changed `docs/report/sections/` file comes from a file in `eval/results/`; none is typed by hand. |

## Rejected whatever the checks say

- A pull request from a member branch (M2-M7) that changes anything under `.github/**` is rejected, whatever its
  checks say: a workflow in the pull request can report a passing check under the name of a required one.
- A pull request whose pasted acceptance-test output shows `SKIPPED` for the member's own tests is rejected.

## Owner's merge checklist

A pull request into a member's own branch runs that branch's copy of the workflows, so it can put a passing `ownership`
check on the same commit as the member's pull request into `main`: the checks alone do not show that the guard passed.
M1, the repository owner, merges every M2–M7 pull request by hand, and only once these steps hold on its last commit (a
new push starts them over).

First, from a clean checkout of `main`, with Postgres up and `POSTGRES_URL` and `POSTGRES_OWNER_URL` set, run
`python scripts/grade_pr.py <number>`. It runs steps 1–3 below and prints PASS, FAIL or N-A for each of its checks; it
exits 0 only when none fails, and it runs no code of the pull request before `main`'s ownership check passes. Step 4
stays a read of the commit list. The manual steps below are the fallback when the script cannot run.

1. The pull request's base branch is `main`. Close any pull request whose base is another branch, and look for other
   open pull requests with the same head commit.
2. In a clean checkout of current `main` (`git switch main && git pull --ff-only`), fetch the pull request's head and
   run `main`'s copy of `scripts/check_ownership.py` on it with the pull request's number, head branch and author
   login. It must exit 0:

   ```bash
   git fetch origin pull/<number>/head &&
     python scripts/check_ownership.py --branch <head branch> --base origin/main --head FETCH_HEAD \
       --author <author login> --owner afel6
   ```

3. In a separate worktree of that commit (`git worktree add --detach ../pr-<number> FETCH_HEAD`), with Postgres up and
   `POSTGRES_URL` and `POSTGRES_OWNER_URL` set as in CI, `python -m pytest tests/acceptance/test_m<n>_*.py -v` shows
   every test `PASSED`, none `SKIPPED` or `XFAIL`, and `python -m pytest --ignore=tests/security` is green.
4. The commit list (`git log --format='%h %an %s' origin/main..FETCH_HEAD`, in the `main` checkout) holds only the
   member's own work on their own files; a commit another collaborator pushed to the branch needs a reason in the
   pull request.
