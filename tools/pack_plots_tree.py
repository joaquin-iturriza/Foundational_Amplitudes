"""Pack the plots of run dirs already on a site, as sweep/run_trial.py does at trial end (run_trial._pack_plots: the
.png/.pdf of every plots_<i>/ into <run dir>/plots.tar, checked against the disk before the originals go), to free
files on a quota-bound site (Jean Zay WORK, 2026-12-16). A unit is runs/<family>/<sub> and, after its subs,
runs/<family> itself; a unit with any file changed within --skip-min minutes (a running job writing to it) is skipped.
    python tools/pack_plots_tree.py [--root runs] [--shard i/N] [--skip-min 60]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep.run_trial import _pack_plots  # noqa: E402


def units(root):
    out = []
    for fam in sorted(os.listdir(root)):
        f = os.path.join(root, fam)
        if os.path.islink(f) or not os.path.isdir(f):
            continue
        out += [os.path.join(f, s) for s in sorted(os.listdir(f))
                if os.path.isdir(os.path.join(f, s)) and not os.path.islink(os.path.join(f, s))]
        out.append(f)   # after its subs: only plots dirs of the family dir itself are left to pack
    return out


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
    todo = [u for k, u in enumerate(units(a.root)) if k % n == i]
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
