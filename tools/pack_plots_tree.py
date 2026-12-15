"""Pack the plots of run dirs already on a site, as sweep/run_trial.py does at trial end (run_trial._pack_plots: the
.png/.pdf of every plots_<i>/ into <run dir>/plots.tar, checked against the disk before the originals go), to free
files on a quota-bound site (Jean Zay WORK, 2026-12-16). A unit is runs/<family>/<sub> and, after its subs,
runs/<family> itself (a family that is a run dir: one unit); jobs are sharded by family; a unit with any file changed within --skip-min minutes (a running job writing to it) is skipped.
    python tools/pack_plots_tree.py [--root runs] [--shard i/N] [--skip-min 60]
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep.run_trial import _pack_plots  # noqa: E402


def families(root):
    return [os.path.join(root, f) for f in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, f)) and not os.path.islink(os.path.join(root, f))]


def units(f):
    """A family's units: its subs, then the family itself (only its own plots dirs are left by then). A family that
    is itself a run dir (a plots_<i>/ directly in it) is one unit, so its sigma_stage goes in its tar."""
    if any(re.fullmatch(r"plots_\d+", s) for s in os.listdir(f)):
        return [f]
    return [os.path.join(f, s) for s in sorted(os.listdir(f))
            if os.path.isdir(os.path.join(f, s)) and not os.path.islink(os.path.join(f, s))] + [f]


def recent(d, cutoff):
    for r, _, fs in os.walk(d):
        for x in fs:
            try:
                if os.lstat(os.path.join(r, x)).st_mtime > cutoff:
                    return True
            except OSError:
                pass
    return False


def has_plots(d):
    return any(x.startswith("plots_") for _, ds, _ in os.walk(d) for x in ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--skip-min", type=float, default=60)
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    cutoff = time.time() - 60 * a.skip_min
    # sharded by family, so no two jobs pack a family and its subs at once (2026-12-16: unit-level shards raced)
    todo = [u for k, f in enumerate(families(a.root)) if k % n == i for u in units(f)]
    packed = skipped = 0
    for u in todo:
        if not has_plots(u):
            continue
        if recent(u, cutoff):
            skipped += 1
            print(f"SKIP_RECENT {u}", flush=True)
            continue
        try:
            _pack_plots(u)
        except OSError as e:   # one unit failing leaves the others to pack
            print(f"PACK_FAIL {u}: {e}", flush=True)
            continue
        packed += 1
    print(f"PACK_PLOTS_DONE shard={a.shard} units={len(todo)} packed_units={packed} skipped_recent={skipped}", flush=True)


if __name__ == "__main__":
    main()
