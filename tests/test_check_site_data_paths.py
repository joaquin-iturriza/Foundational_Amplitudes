"""check_site_data --paths: a default-share mixture lists its component pools, and one recipe's sampling never
carries into the next recipe of the same call; its cached check plan still reads the data live and is rebuilt when
a file it read changes."""
import json, os, subprocess, sys, tempfile
import numpy as np
import yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = {"name": "v4_bb_abbh", "sqrts": [155, 6000], "n_train": 100, "n_val": 10, "n_test": 10}
MIX = {"mode": "mixture", "f_fwd": 0.15, "fwd_cand": 1 / 3, "f_default": 0.25, "default_source": "dsh_bb_abbh"}


def run(t, *args):
    env = dict(os.environ, SCRATCH=t, DATA_DIR=t, AMP_SITE_DATA_CACHE=os.path.join(t, "cache.json"))
    return subprocess.run([sys.executable, "tools/check_site_data.py", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True).stdout


def paths(t, *specs):
    return {l.split(" ", 1)[1] for l in run(t, "--paths", *specs).splitlines() if l.startswith("POOL ")}


def line_of(out, spec):
    return next(l for l in out.splitlines() if l.startswith(os.path.basename(spec) + ":"))


def test_mixture_components_and_no_carry_over():
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a.yaml"), os.path.join(t, "b.yaml")
        yaml.safe_dump({"processes": [dict(P, sampling=MIX)]}, open(a, "w"))
        yaml.safe_dump({"processes": [P]}, open(b, "w"))
        pa, pb, pab = paths(t, a), paths(t, b), paths(t, a, b)
        assert any("dsh_bb_abbh" in f for f in pa)          # the mixture's default-share pools are listed
        assert not any("dsh_bb_abbh" in f for f in pb)
        assert pab == pa | pb
        assert line_of(run(t, a, b), b) == line_of(run(t, b), b)   # b after a resolves as b alone (no carried sampling)


def test_alphas_sidecar_and_parts():
    """a present pool's .alphas.npy is listed, and the bytes present are summed per part"""
    with tempfile.TemporaryDirectory() as t:
        b = os.path.join(t, "b.yaml")
        yaml.safe_dump({"processes": [P]}, open(b, "w"))
        val = next(f for f in paths(t, b) if "_val" in f and f.endswith(".npy"))
        al = val[:-len(".npy")] + ".alphas.npy"
        for f, n in ((val, 1000), (al, 80)):
            open(f, "wb").write(b"x" * n)
        out = run(t, "--paths", b)
        assert f"POOL {al}" in out.splitlines()
        assert "PRESENT_val 2 files, 0.000 GB" in out and "PRESENT_train 0 files" in out
        car = os.path.join(ROOT, "data", "diagrams", "v4_bb_abbh.diagrams.json")
        made = not os.path.exists(car)
        if made:
            os.makedirs(os.path.dirname(car), exist_ok=True); open(car, "w").write("{}")
        try:   # a sidecar is listed only under --paths, never in the status lines setup.sh --verify prints
            assert f"SIDECAR {car}" in run(t, "--paths", b).splitlines() and "SIDECAR" not in run(t, b)
        finally:
            if made:
                os.remove(car)


def test_cached_plan():
    """a warm run prints what the cold one did, sees a pool written since (the filesystem is read every run), and a
    changed recipe rebuilds the plan"""
    with tempfile.TemporaryDirectory() as t:
        b = os.path.join(t, "b.yaml")
        yaml.safe_dump({"processes": [P]}, open(b, "w"))
        cold = run(t, "--list", b)
        assert "3 pools not prebuilt" in line_of(cold, b)
        assert run(t, "--list", b) == "".join(l + "\n" for l in cold.splitlines() if "SAMPLING" not in l)
        (e,) = json.load(open(os.path.join(t, "cache.json")))
        val = next(c for c in e["plan"][0]["checks"] if c.get("role") == "val")
        np.save(val["path"], np.zeros((3, 5)))
        json.dump({"recipe_id": val["rid"]}, open(val["path"] + ".recipe.json", "w"))
        assert val["alphas"]                                                  # its alpha_s sidecar is checked
        np.save(val["path"][:-len(".npy")] + ".alphas.npy", np.zeros(2))
        out = line_of(run(t, "--list", b), b)                                # the new pool, read through the cache
        assert "2 pools not prebuilt" in out and "1 pools without per-event alpha_s" in out and "another length" in out
        np.save(val["path"][:-len(".npy")] + ".alphas.npy", np.zeros(3))     # rows read from the .npy headers
        out = line_of(run(t, b), b)
        assert "2 pools not prebuilt" in out and "alpha_s" not in out
        yaml.safe_dump({"processes": [dict(P, n_val=20)]}, open(b, "w"))     # another val pool: the plan is rebuilt
        assert "3 pools not prebuilt" in line_of(run(t, b), b)


def test_warm():
    """--warm (site sync's post_sync) caches the plan and checks nothing; the next run reads it"""
    with tempfile.TemporaryDirectory() as t:
        b = os.path.join(t, "b.yaml")
        yaml.safe_dump({"processes": [P]}, open(b, "w"))
        out = run(t, "--warm", b)
        assert "plan cached: 4 checks" in out and "pools not prebuilt" not in out
        (e,) = json.load(open(os.path.join(t, "cache.json")))
        assert "SAMPLING" not in run(t, b) and "3 pools not prebuilt" in line_of(run(t, b), b)


if __name__ == "__main__":
    test_mixture_components_and_no_carry_over(); test_alphas_sidecar_and_parts(); test_cached_plan(); test_warm(); print("ok")
