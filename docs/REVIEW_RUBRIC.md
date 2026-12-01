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
