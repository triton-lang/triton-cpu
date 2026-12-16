# Best practices guide for upstream bumps

This repository is a fork of `triton-lang/triton`. Our `main` branch is
regularly updated to track upstream development through **merge** commits. As
the ongoing work on the CPU backend has resulted in a history of commits worth
preserving, several downstream forks, and formal releases, we unfortunately
cannot rebase our `main` on top of upstream's `main` branch to preseve a linear
history.

The canonical outcome of an upstream bump shall be an atomic merge commit linked
to an approved PR. Recent bumps (such as
[#340](https://github.com/triton-lang/triton-cpu/pull/340)) have been prepared
according to the following process: 

1.  Determine upstream commit to merge (e.g. `abcd0000`), and create a branch
    `bump-triton-abcd0000` based on current `main`.
2.  Merge `abcd0000` into `bump-triton-abcd0000` and resolve merge conflicts in
    a minimal/mechanical way.
3.  If the pinned LLVM version has changed (see `cmake/llvm-info.json`) and the
    workspace is configured with a local LLVM build (a local debug build is
    recommended for bumping), update and rebuild LLVM accordingly.
4.  Attempt to rebuild the package and adapt to API changes in Triton. For LLVM
    changes, look up the PRs that modified the LLVM pin and take inspiration
    from the fixes made for the first-party backends. Commit the fixes for a
    successful build to `bump-triton-abcd0000`.
5.  Run the CPU-specific lit tests (see `.github/workflows/build-test.yml`) and
    commit fixes.
6.  Run one of the CPU-specific tutorial under `python/tutorials/cpu` to
    smoketest, and fix any fundamental problems to the compiler (integration)
    and runtime.
7.  Run the Python unit tests (see `.github/workflows/build-test.yml` for the
    relevant subset) and triage problems. Often, small fixes re-enable classes
    of test-cases. Commit fixes and note regressions and test-cases to be
    excluded for discussion. Beyond functional problems, watch out for
    compilation-time regressions.
8.  Open a PR "Bump base Triton to abcd0000" with a summary of the changes and
    the test-case triage. Reviewers will have to filter out the incoming commits
    and the merge commit (that's the rationale for keeping conflict resolution
    minimal/mechanical) and focus on the bump-related commits.
9.  Add new commits to `bump-triton-abcd0000` as needed.
10. **DO _NOT_ SQUASH AND MERGE VIA GITHUB!**
11. Did new commits land on `main` in the meantime? See instructions
    [below](#howto-integrate-new-changes-on-our-side-of-the-merge-commit).
12. Locally, squash everything into the merge commit, and update the commit
    message to match the PR:
    ```
    Bump base Triton to abcd0000 (#999)

    ... text from the PR description, formatted to 72 colums ...
    ```
13. Force-push `bump-triton-abcd0000` for bookkeeping in the GitHub UI.
14. Push (not force!) the final merge commit created in step 12 to `main`. This
    will close the PR with the successful "merged" state.

## HOWTO: Integrate new changes on our side of the merge commit

Refer to the merge commit as `$MERGE`. Its parents are `$LOCAL` (local side) and
`$UPSTREAM` (commits pulled in from upstream project, `abcd0000` in the running
example). We want to integrate new commits up to `$NEWMAIN` on the local side.
List the commits on top of `$MERGE` as `$FIXES`, or alternatively, squash them
into a single commit sitting on top of `$MERGE` as a preparation.

```shell
NEWTREE=$(git merge-tree --write-tree --merge-base $LOCAL $MERGE $NEWMAIN)
NEWMERGE=$(git commit-tree $NEWTREE -p $NEWMAIN -p $UPSTREAM \
            -m "Merge commit 'abcd0000' into bump-triton-abcd0000")
git reset --hard $NEWMERGE
git cherry-pick $FIXES
```
