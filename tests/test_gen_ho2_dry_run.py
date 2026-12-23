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


def test_u2b2uugg_searches_lr_alone_at_the_fixed_batch(monkeypatch):
    """The fixed-batch configs: as committed, one batch per D for all three arms, only the lr searched, and nothing else
    changed from the config each comes from."""
    sys.path.insert(0, str(ROOT / "sweep"))
    import gen_ho2 as g
    import yaml
    out = {}
    monkeypatch.setattr(g, "_w", lambda p, t: out.update({pathlib.Path(p): t}))
    g.u2_uugg_b2_cells()
    assert len(out) == 17
    batch = {}
    for p, t in out.items():
        assert p.read_text() == t, p
        c, name = yaml.safe_load(t), p.stem.replace("sweep_config_", "")
        old = g.load(name.replace("ho2_scrU2b2", "ho2_scrU2").replace("U2b2", "U2srch"))
        assert [x["name"] for x in c["search_space"]] == ["training.lr"]
        f, f0 = c["fixed_params"], old["fixed_params"]
        diff = {k: f.get(k) for k in f.keys() | f0.keys() if f.get(k) != f0.get(k)}
        batch.setdefault(name.split("_n")[1], set()).add(diff.pop("training.batchsize"))
        assert diff == ({"data.drop_properties": "[]"} if "scr" in name else {})
        assert c["fidelity_schedule"] == old["fidelity_schedule"] and c["n_trials"] == old["n_trials"]
    assert len(batch) == 6 and all(len(b) == 1 for b in batch.values())
