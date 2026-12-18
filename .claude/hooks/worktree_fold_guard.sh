#!/usr/bin/env bash
# PreToolUse(Bash) hook — refuse to delete a worktree whose RESULTS have not been folded
# back into the trunk.
#
# Why: `git merge` brings back a worktree's CODE and nothing else. Sweep results, run dirs,
# eval .npz, satlogs, generated datasets and figures are gitignored, so they exist only
# inside the worktree and are destroyed by `git worktree remove` / `rm -rf worktrees/...`.
# This has already lost real results: the 12-trial `sweeps/l2_poly_uugg` DyHPO sweep behind
# the polynomial-keep-rule figure no longer exists anywhere on disk, so that figure's left
# panel renders empty and cannot be rebuilt without re-running the sweep on GPU.
#
# The hook blocks the deletion and points at scripts/fold_worktree.sh, which copies the
# result files into the trunk. It then re-checks the filesystem: a name-keyed "already
# folded" memo cannot notice an INCOMPLETE fold, which is how a missing extension nearly
# destroyed 327 config.yaml files while the guard reported everything fine.
set -uo pipefail
REPO="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
FOLDER="$REPO/scripts/fold_worktree.sh"

# Single source of truth for WHICH files count as results: read RESULT_EXTS out of the fold
# script rather than keeping a second list here. Two hand-maintained lists drifting apart is
# precisely what caused the original data loss (the fold omitted yaml while the guard was
# happy), so the guard must ask the folder what it folds.
EXTS=$(sed -n 's/^RESULT_EXTS="\(.*\)"$/\1/p' "$FOLDER" 2>/dev/null)
[ -z "$EXTS" ] && EXTS="json yaml yml npz npy png pdf csv pkl txt log out sh"
# Filter by extension in the loop rather than building a find expression: unquoted
# `-name *.json` tokens get pathname-expanded by the shell before find ever sees them.

input=$(cat)
# Only a command that destroys a worktree (design 2026-12 C10; every recorded refusal was text naming a worktree path):
# a `git worktree remove <path>` command, or an `rm` with a recursive flag of a path under worktrees/<name>, read as
# command words by cmdparse.py (prose, quoted strings, heredoc data and readers never match). A path through a variable
# set in the same command (W=worktrees/x; rm -rf $W) or relative to the cwd is resolved. Prints the worktree names.
# shortcut: a command cmdparse cannot parse falls back to the old raw match (rm word, recursive flag, worktrees/ text).
names=$(printf '%s' "$input" | REPO="$REPO" HOOKDIR="$(dirname "${BASH_SOURCE[0]}")" python3 -c '
import json, os, re, sys
sys.path.insert(0, os.environ["HOOKDIR"])
import cmdparse
try:
    inp = json.load(sys.stdin)
except Exception:
    sys.exit(0)
cmd = (inp.get("tool_input") or {}).get("command") or ""
cwd = inp.get("cwd") or os.getcwd()
wroot = os.path.realpath(os.path.join(os.environ["REPO"], "worktrees"))
cmds = cmdparse.commands(cmd)
if cmds is None:
    B = r"(^|[;&|(`])\s*(\S*/)?rm\s"
    if re.search(B + r"[^;&|]*(\s-[A-Za-z]*[rR]|--recursive)[^;&|]*worktrees/", cmd) or \
       re.search(r"\bgit\b[^;&|\n]*\bworktree\s+remove\b", cmd):
        print("\n".join(sorted(set(re.findall(r"worktrees/([A-Za-z0-9._-]+)", cmd)))))
    sys.exit(0)
env = dict(re.findall(r"(?:^|[\s;&|(])([A-Za-z_]\w*)=([^\s;&|()]+)", cmd))
def expand(w):
    return re.sub(r"\$\{?([A-Za-z_]\w*)\}?", lambda m: env.get(m.group(1), m.group(0)).strip("\x27\""), w)
def name(path):
    p = os.path.realpath(os.path.join(cwd, os.path.expanduser(expand(path))))
    if p.startswith(wroot + os.sep):
        return p[len(wroot) + 1:].split(os.sep)[0]
    m = re.search(r"(?:^|/)worktrees/([A-Za-z0-9._-]+)", expand(path))
    return m.group(1) if m else None
out = set()
for ws in cmds:
    p = cmdparse.prog(ws)
    args = []
    if p == "git":
        i = 1
        while i < len(ws) and ws[i].startswith("-"):
            i += 2 if ws[i] in ("-C", "-c") else 1
        if ws[i:i + 2] == ["worktree", "remove"]:
            args = [w for w in ws[i + 2:] if not w.startswith("-")]
    elif p == "rm" and any(w == "--recursive" or re.match(r"^-[A-Za-z]*[rR]", w) for w in ws[1:]):
        args = [w for w in ws[1:] if not w.startswith("-")]
    out |= {n for n in map(name, args) if n}
print("\n".join(sorted(out)))
' 2>/dev/null)
[ -z "$names" ] && exit 0

for n in $names; do
  wt="$REPO/worktrees/$n"
  [ -d "$wt" ] || continue
  # Self-validating check: is any result file in the worktree ABSENT from the trunk?
  # A name-keyed "already folded" record goes stale the moment a worktree of the same name
  # is recreated, and it cannot notice a fold that was incomplete -- which is exactly how
  # 327 config.yaml files were nearly lost. Ask the filesystem instead of a memo.
  pending=""
  while IFS= read -r src; do
    ext="${src##*.}"
    case " $EXTS " in *" $ext "*) ;; *) continue ;; esac
    rel="${src#"$wt"/}"
    # tracked files come back through the merge; only untracked results are at risk
    if git -C "$wt" ls-files --error-unmatch "$rel" >/dev/null 2>&1; then continue; fi
    if [ ! -e "$REPO/$rel" ]; then pending="$rel"; break; fi
  done < <(find "$wt"/sweeps "$wt"/runs "$wt"/analysis "$wt"/plots "$wt"/compare_models \
                "$wt"/data_* "$wt"/satlogs -type f 2>/dev/null)
  [ -z "$pending" ] && continue

  {
    echo "BLOCKED by worktree_fold_guard: worktree 'worktrees/$n' still holds results that"
    echo "exist NOWHERE ELSE. Merging the branch does not move them -- they are gitignored,"
    echo "so removing the worktree destroys them permanently."
    echo
    echo "Remove it with the one command that folds them first, then removes it and its merged branch:"
    echo "  bash scripts/remove_worktree.sh worktrees/$n"
    echo
    echo "First still-missing file: $pending"
    echo "Then run that command. (This already cost the l2_poly_uugg sweep once.)"
  } >&2
  exit 2
done
exit 0
