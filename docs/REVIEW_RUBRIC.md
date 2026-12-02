# Pull request review rubric

M1 grades every pull request from a member branch (`m<n>-<topic>`) against the items below before merging it.

## Grade

- Each item scores 0–10. An item that does not apply is left out: item 3 when the pull request changes no code and
  no pending flag (a report-section or docs-only pull request), item 7 when it changes no report section,
  no `eval/results/readmission_flat.json` and no `eval/results/report_tables.md`.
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
| 7 | Report section has no unmeasured numbers | Every measured number (a score, rate, accuracy, time or count of results) in a changed `docs/report/sections/` file comes from a file in `eval/results/`; none is typed by hand. `eval/results/report_tables.md` is no source: a number there counts only when the JSON file its section names holds it. When the pull request changes `readmission_flat.json` or `report_tables.md`, the rerun below gives the same files. |

The rerun of item 7: on a clean `main` that holds M8's merged code, after `scripts/grade_pr.py` has fetched the head
commit, M1 puts the pull request's two files in the index only, deletes `main`'s own copies, if any, and writes both
files again:

```bash
git restore --source <head sha> --staged eval/results &&
rm -f eval/results/readmission_flat.json eval/results/report_tables.md &&
python -c "from eval import run_all_benchmarks as r; r.BENCHMARKS['readmission_flat'](); r.write_report_tables(r.RESULTS_DIR, r.RESULTS_DIR / 'report_tables.md')" &&
git diff --exit-code -- eval/results
```

The chain must exit 0 and show no difference; then M1 brings `main` back to a clean tree. Result files of code
that is not merged cannot be checked this way: they come in a later pull request.

## Rejected whatever the checks say

- A pull request from a member branch (M2-M8) that changes anything under `.github/**` is rejected, whatever its
  checks say: a workflow in the pull request can report a passing check under the name of a required one.
- A pull request whose pasted acceptance-test output shows `SKIPPED` for the member's own tests is rejected.

## Owner's merge checklist

A member's branch can carry its own workflows, and any collaborator can push to it. A pull request into a member's own
branch runs that branch's copy of ci.yml for the same branch and commit, and a workflow on any branch can create a check
run named `ci` or `ownership` on any commit: the checks GitHub shows do not prove that the tests ran or that the guard
passed. M1, the repository owner, merges every M2–M8 pull request by hand, and only once these steps hold on its last
commit (a new push starts them over).

Before inviting anyone, M1 fills every member's GitHub login in the `logins` map of `docs/OWNERSHIP.yaml` on `main`: a
member branch whose member has no login there fails the ownership step.

Never run a member's pull request code on your machine while signed in to GitHub; CI runs it with a read-only token,
and `scripts/grade_pr.py` reads that result.

From a clean checkout of `main`, run `python scripts/grade_pr.py <number>`. It runs no code of the pull request and
prints one line, PASS, FAIL or N-A, for each of these steps, stopping at the first FAIL:

1. main: `main` is checked out with a clean working tree and, fetched by full ref without tags, equals `origin/main`.
2. pull request: the pull request is open and its base is `main`.
3. head branch: every pull request from the head branch, open or closed, has base `main` and never had its base
   changed, and only the pull request's author or the owner pushed to the branch, one of them the head commit.
   Otherwise the member pushes the work to a new branch and opens a new pull request from it.
4. head commit: the fetched head is the commit gh names, and `main`'s commit is an ancestor of it (rebase it otherwise).
5. ownership: `main`'s `scripts/check_ownership.py` passes the head commit against `main`'s commit.
6. ci: the newest `ci.yml` workflow run for a pull request from the head branch at the head commit succeeded.
   grade_pr then reads the head branch's pull requests and their events again, so one opened during grading is seen.
7. member flag: on an M2–M8 branch, PASS once the head commit has nothing at `tests/acceptance/pending/M<n>`, N-A while
   it has (a file, folder, link or submodule there all keep the member's tests expected failures: no task claimed yet)
   and on `core-*` and `m1-*` branches.

It exits 0 only when no step fails. Then read the commit list,
`git log --format='%h %s' refs/remotes/origin/main..<head sha>`: it holds only the member's own work on their own files.
Merge only with the command grade_pr printed last,
`gh api -X PUT repos/afel6/aegismed-4m/pulls/<number>/merge -f merge_method=squash -f sha=<sha>`, `<sha>` being the
full head commit id. GitHub refuses that merge unless the pull request's head is still `<sha>`, so only the graded
commit is merged. `gh pr merge` is refused under this repository's rulesets. Never use the web merge button, never
auto-merge.

When grade_pr cannot run, check the same by hand, naming commits by full ref or commit id only, from a clean checkout
of `main`. A branch or base name that only looks right (a letter of another alphabet, a zero-width space) does not
pass, so let jq compare names, as the commands below do, never your eye. First read the head commit and head branch:

```bash
gh pr view <number> --json headRefOid,headRefName \
  --jq '.headRefOid, .headRefName, (.headRefName | test("^(m[1-8]|core)-[a-z0-9-]+$"))'
```

The first line is `<head sha>` and the second `<head branch>`. Go on only when the third line is `true`: the branch is
`m<n>-<topic>` or `core-<topic>` in lowercase letters, digits and hyphens. The guard refuses any other name.

1. The newest ci workflow run for a pull request from the head branch of this repository at the head commit
   succeeded. Read workflow runs, never a check run or commit status of the same name, which any workflow or
   collaborator can create:

   ```bash
   gh api -X GET repos/{owner}/{repo}/actions/runs -f head_sha=<head sha> -f event=pull_request -f per_page=100 \
     --jq '.total_count, ([.workflow_runs[] | select(.path == ".github/workflows/ci.yml"
       and .event == "pull_request" and .head_sha == "<head sha>"
       and .head_branch == "<head branch>" and .head_repository.full_name == "afel6/aegismed-4m")]
       | length, ([.[].id] | length - (unique | length)), (max_by(.id) | [.id, .status, .conclusion] | @tsv))'
   ```

   It prints `total_count`, the number of ci.yml runs for a pull request from the head branch of this repository at
   the head commit, how many of their ids repeat, and the run with the largest id. Pass when these four lines are
   100 or less, 1 or more, 0 and `<id> completed success`. The runs are read first because a pull request opened
   after this read still shows in the list step 2 reads after it.
2. The pull request's base branch is `main`, and so is the base of every pull request from its head branch, open or
   closed, none of them ever moved to another base. List them, then read each one's events:

   ```bash
   gh api -X GET --paginate repos/{owner}/{repo}/pulls -f head=afel6:<head branch> -f state=all \
     --jq '.[] | [.number, .base.ref, (.base.ref == "main")] | @tsv'
   gh api -X GET --paginate repos/{owner}/{repo}/issues/<each number>/events --jq '.[].event'
   ```

   The list holds this pull request, the third column is `true` on every line, and no events list holds
   `base_ref_changed` or `automatic_base_change_succeeded`. Otherwise the member pushes the work to a new branch and
   opens a new pull request from it.
3. Only the pull request's author or you pushed to the head branch, one of them the head commit (a commit's author
   name proves nothing about who pushed it):

   ```bash
   gh api -X GET --paginate repos/{owner}/{repo}/activity -f ref=refs/heads/<head branch> \
     --jq '.[] | [.actor.login, .activity_type, .after] | @tsv'
   ```

4. Fetch `main` and the pull request's head without tags, bring `main` up to `origin/main`, and check that the fetched
   head is the head commit `gh pr view <number> --json headRefOid` names:

   ```bash
   git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main \
     +refs/pull/<number>/head:refs/grade/pr-<number> &&
     git merge --ff-only refs/remotes/origin/main &&
     git rev-parse --verify --end-of-options refs/grade/pr-<number>
   ```

5. `git merge-base --is-ancestor refs/remotes/origin/main refs/grade/pr-<number>` exits 0; otherwise the member
   rebases the branch onto `main` and pushes.
6. `main`'s copy of `scripts/check_ownership.py` exits 0:

   ```bash
   python scripts/check_ownership.py --branch <head branch> --base refs/remotes/origin/main \
     --head refs/grade/pr-<number> --author <author login> --owner afel6
   ```

7. `git ls-tree refs/grade/pr-<number> -- tests/acceptance/pending/M<n>` prints nothing once the member claims the
   task. Then read the commit list (`git log --format='%h %s' refs/remotes/origin/main..refs/grade/pr-<number>`): it
   holds only the member's own work on their own files, as above. Merge with the command above, `<sha>` being
   `<head sha>`.
