"""prebuild_recipes.py on an entry asking no val or test events (recipes/mimic_stageb.yaml: n_val = n_test = 0, the
grown pools are train-role only): replays FA-ccin2p3-580ffe9c, whose 24 shards died at split_counts(0, 0)
(ZeroDivisionError); a role of 0 events is now skipped, the train pool built."""
import glob, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_zero_val_test_roles():
    with tempfile.TemporaryDirectory() as d:
        spec = os.path.join(d, "zero.yaml")
        with open(spec, "w") as f:
            f.write("sampling: {mode: mixture}\nprocesses:\n  - {name: syn_00000, sqrts: [25, 1000], n_train: 200, n_val: 0, n_test: 0}\n")
        env = dict(os.environ, AMP_FROZEN_DIR=os.path.join(d, "frozen"), AMP_TRAIN_CACHE_DIR=os.path.join(d, "cache"))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "prebuild_recipes.py"), spec, "--workers", "1", "--min-free-gb", "0"],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        made = [os.path.basename(p) for p in glob.glob(os.path.join(d, "**", "syn_00000*.npy"), recursive=True)]
        assert made and all("train" in m or "val" not in m and "test" not in m for m in made), made
        assert not glob.glob(os.path.join(d, "frozen", "syn_00000*.npy")), "no val/test pool for a role of 0 events"


if __name__ == "__main__":
    test_zero_val_test_roles(); print("OK")
