"""Replays the KIT value that leaked at 140e31a0e (D808/D809): no numeric token in the committed KIT two-loop code
(git grep over HEAD) nor in the staged diff is one of the values listed in the gitignored
backups/kit_2026-12-04/leaked_values.txt (one per line; absent list: skipped with a note). No value is kept here.
Run: python3 tests/test_kit_leak_replay.py"""
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_c = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                    capture_output=True, text=True).stdout.strip()
LIST = os.path.join(os.path.dirname(_c) if _c else ROOT, "backups", "kit_2026-12-04", "leaked_values.txt")
PATHS = ["analysis/kit_twoloop", "loop_factor.py", "tools/kit_hardps.py", "tools/eval_delta.py", "sweep/gen_ho2.py",
         "experiment.py", "tests"]
NUM = re.compile(r"(?<![\w.])\d+\.\d+")


def _listed():
    return set(open(LIST).read().split()) if os.path.exists(LIST) else set()


def test_committed_and_staged_clean():
    leaked = _listed()
    if not leaked:
        print(f"note: {LIST} absent, nothing replayed")
        return
    for v in leaked:   # the list is read as the checker reads text
        assert NUM.findall("x " + v + " y") == [v], v
    tree = subprocess.run(["git", "-C", ROOT, "grep", "-h", "-E", r"[0-9]\.[0-9]", "HEAD", "--"] + PATHS,
                          capture_output=True, text=True).stdout
    staged = subprocess.run(["git", "-C", ROOT, "diff", "--cached"], capture_output=True, text=True).stdout
    assert not (set(NUM.findall(tree)) | set(NUM.findall(staged))) & leaked, \
        "a KIT value leaked before (backups/kit_2026-12-04/leaked_values.txt) is back in a committed file"


if __name__ == "__main__":
    test_committed_and_staged_clean()
    print("ok")
