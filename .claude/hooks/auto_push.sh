#!/usr/bin/env bash
# Stop hook — push any unpushed commits to origin automatically at end of turn.
#
# Why: the git workflow says "push after every significant change", but relying on
# the model to remember (and not ask permission) is unreliable. This makes it
# deterministic. It only pushes work that is ALREADY COMMITTED — it never creates
# commits and never touches `main` (a generated artifact). Failures are non-fatal
# (printed, exit 0) so a push problem never blocks the session.
set -uo pipefail
REPO="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" 2>/dev/null || exit 0

# Every committed trunk commit goes out (design 2026-12 C10): the git hooks (.githooks pre-commit, pre-push) check
# the claims and KIT values; the old gate on `plan claims --verified` went stale on 12-17 and held every push.
# Walk the worktrees for the one on trunk (the main checkout); every other branch is skipped.
git worktree list --porcelain 2>/dev/null | awk '/^worktree /{print $2}' | while read -r wt; do
  br=$(git -C "$wt" symbolic-ref --quiet --short HEAD 2>/dev/null) || continue
  [ -z "$br" ] && continue
  [ "$br" = "trunk" ] || continue   # main is published by scripts/publish_main.sh; feature branches stay local

  # Only trunk goes to origin (D334, 2026-11-09: 97 remote branches, most merged feature, agent and trial branches
  # this hook had published and nothing deleted). A feature branch lives in its worktree until it merges into trunk,
  # which is what reaches origin; scripts/remove_worktree.sh deletes any remote copy left from before.
  ahead=$(git -C "$wt" rev-list --count '@{u}'..HEAD 2>/dev/null || echo 1)
  if [ "${ahead:-0}" -gt 0 ]; then
    if git -C "$wt" push --quiet origin "HEAD:refs/heads/trunk" 2>/dev/null; then
      echo "[auto-push] trunk: pushed $ahead commit(s) to origin"
    else
      echo "[auto-push] trunk: push of $ahead commit(s) FAILED (push manually)"
    fi
  fi
done
exit 0

