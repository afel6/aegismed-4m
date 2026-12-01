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

Never run a member's pull request code on your machine while signed in to GitHub; CI runs it with a read-only token,
and `scripts/grade_pr.py` reads that result.

From a clean checkout of `main`, run `python scripts/grade_pr.py <number>`. It runs no code of the pull request and
prints one line, PASS, FAIL or N-A, for each of these steps, stopping at the first FAIL:

1. main: `main` is checked out with a clean working tree and, fetched by full ref without tags, equals `origin/main`.
2. pull request: the pull request is open and its base is `main`.
3. same head: no other pull request has the same head commit and a base other than `main`.
4. head commit: the fetched head is the commit gh names, and `main`'s commit is an ancestor of it (rebase it otherwise).
5. ownership: `main`'s `scripts/check_ownership.py` passes the head commit against `main`'s commit.
6. ci: the latest `ci` and `ownership` check runs of the head commit come from GitHub Actions and succeeded.
7. member flag: on an M2–M7 branch, PASS once the head commit has no `tests/acceptance/pending/M<n>` flag left, N-A
   while it has (no task claimed yet) and on `core-*` and `m1-*` branches.

It exits 0 only when no step fails. Then read the commit list,
`git log --format='%h %an %s' refs/remotes/origin/main..<head sha>`: it holds only the member's own work on their own
files, and a commit another collaborator pushed to the branch needs a reason in the pull request. Merge only with the
command grade_pr printed last, `gh pr merge <number> --squash --match-head-commit <sha>`. If gh refuses because the
merge needs the owner's ruleset bypass, add `--admin` and keep `--match-head-commit`. Never use the web merge button,
never `--auto`.

When grade_pr cannot run, check the same by hand, naming commits by full ref or commit id only, from a clean checkout
of `main`:

1. The pull request's base branch is `main`. Close any pull request whose base is another branch, and look for other
   pull requests with the same head commit.
2. Fetch `main` and the pull request's head without tags, bring `main` up to `origin/main`, and check that the fetched
   head is the head commit `gh pr view <number> --json headRefOid` names:

   ```bash
   git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main \
     +refs/pull/<number>/head:refs/grade/pr-<number> &&
     git merge --ff-only refs/remotes/origin/main &&
     git rev-parse --verify --end-of-options refs/grade/pr-<number>
   ```

3. `git merge-base --is-ancestor refs/remotes/origin/main refs/grade/pr-<number>` exits 0; otherwise the member
   rebases the branch onto `main` and pushes.
4. `main`'s copy of `scripts/check_ownership.py` exits 0:

   ```bash
   python scripts/check_ownership.py --branch <head branch> --base refs/remotes/origin/main \
     --head refs/grade/pr-<number> --author <author login> --owner afel6
   ```

5. `gh pr checks <number>`, or the check runs read
   `gh api -X GET repos/{owner}/{repo}/commits/<head sha>/check-runs -f filter=latest`, shows `ci` and `ownership`
   passed on the head commit, both from GitHub Actions.
6. The commit list (`git log --format='%h %an %s' refs/remotes/origin/main..refs/grade/pr-<number>`) holds only the
   member's own work on their own files, as above. Then merge with the command above, `<sha>` being the head commit.
