import subprocess, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_dry_run_writes_nothing():
    cmd = ["git", "-C", str(ROOT), "status", "--porcelain", "sweep", "recipes"]
    before = subprocess.run(cmd, capture_output=True, text=True).stdout
    subprocess.run([sys.executable, str(ROOT / "sweep/gen_ho2.py"), "ftu2", "--dry-run"], check=False)
    assert subprocess.run(cmd, capture_output=True, text=True).stdout == before


def test_ftu2uugg_changes_only_target_and_batch(monkeypatch):
    """Step 42's configs: the committed files are what the generator writes, and each differs from its V2/B config only
    in the target keys, the whole test, the two smallest batches, the seed, the name and the time limit."""
    sys.path.insert(0, str(ROOT / "sweep"))
    import gen_ho2 as g
    import yaml
    out = {}
    monkeypatch.setattr(g, "_w", lambda p, t: out.update({pathlib.Path(p): t}))
    g.ft_u2_uugg_cells()
    assert len(out) == 12
    seeds = set()
    for p, t in out.items():
        assert p.read_text() == t, p
        new, old = yaml.safe_load(t), g.load(p.stem.replace("sweep_config_", "").replace("U2srch", ""))
        f, f0 = new.pop("fixed_params"), old.pop("fixed_params")
        assert {k: f.get(k) for k in f.keys() | f0.keys() if f.get(k) != f0.get(k)} == {
            "data.target_loop_subtract": "U2", "data.eval_subsample": "null", "fine_tune.target_switch": "vbsu"}
        s, s0 = ({x.pop("name"): x for x in c.pop("search_space")} for c in (new, old))
        assert s.pop("training.batchsize")["choices"] == sorted(s0.pop("training.batchsize")["choices"], key=int)[:2]
        assert s == s0
        seeds.add(new["dyhpo"].pop("seed")), old["dyhpo"].pop("seed")
        for c in (new, old):
            c.pop("sweep_name"), c["cluster"].pop("time")
        assert new == old, p
    assert len(seeds) == 12
