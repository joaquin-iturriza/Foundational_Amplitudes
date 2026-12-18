"""submit_guard's data check (E3072): the training recipe an arm picks, and the pass for a job chained on its prebuild.
The site read itself (tools/check_site_data.py over `site run`) is not run here."""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import os, sqlite3, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

SCRIPT = open(os.path.join(ROOT, "scripts", "job_catalog_v3_short.sh")).read()


def test_arm_recipe():
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon_default50") == "recipes/catalog_v4_default50_train.yaml"
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon_default25_seed2") == "recipes/catalog_v4_default25_train.yaml"
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon_pp_seed2") == "recipes/catalog_v4_pp_mixed_train.yaml"
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon") == "recipes/catalog_v4_base_train.yaml"
    assert g.arm_recipe(SCRIPT, "dimensionless") == "recipes/catalog_v3_train.yaml"        # the default before the case
    assert g.arm_recipe("echo no recipe\n", "x") is None


def _db(rows):
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    c = sqlite3.connect(f)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, site TEXT, job TEXT, sched_id TEXT, state TEXT, note TEXT)")
    c.executemany("INSERT INTO runs VALUES (?,?,?,?,?,?,?)", rows)
    c.commit(); c.close()
    return f


def test_chained_on_prebuild_passes_without_read():
    g.RUNS_DB = _db([("FA-ccin2p3-a", "FA", "ccin2p3", "scripts/job_catalog_v4_regen.sh", "111", "PENDING",
                      "mixture prebuild catalog_v4_default50_train.yaml shard 0 of 8"),
                     ("FA-ccin2p3-b", "FA", "ccin2p3", "scripts/job_catalog_v3_short.sh", "222", "RUNNING", "smoke")])
    calls = []
    g._site_data_ok = lambda site, r: (calls.append(r), (False, "missing"))[1]
    sub = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x --hdr=--dependency=afterok:%s -- %s"
    assert g.data(cmdparse.commands(sub % ("111", "v4_dimensionless_muon_default50"))) == [] and not calls
    # chained on a job that is not its prebuild (the smoke, as on 2026-10-30): read on the site, refused
    assert g.data(cmdparse.commands(sub % ("222", "v4_dimensionless_muon_default50"))) and calls
    # the prebuild of the other recipe does not cover default25
    assert g.data(cmdparse.commands(sub % ("111", "v4_dimensionless_muon_default25")))
    # not FA, a dry --check: never read
    calls.clear()
    assert g.data(cmdparse.commands("site submit ccin2p3 XX scripts/job_catalog_v3_short.sh -- v4_dimensionless_muon")) == []
    assert g.data(cmdparse.commands("site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --check -- "
                                    "v4_dimensionless_muon")) == [] and not calls


def test_eval_mode_skips_train_recipe_unless_sigma_stage():
    g._site_data_ok = lambda site, r: (False, "missing")
    sub = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x -- %s eval"
    assert g.data(cmdparse.commands(sub % "dan_c_best")) == []
    assert g.data(cmdparse.commands(sub % "v4_het_long_best"))


def test_prebuild_job_itself_not_refused():
    g._site_data_ok = lambda site, r: (False, "missing")
    cmd = ("site submit ccin2p3 FA scripts/prebuild_recipes.sh --item draft_rewrite -- "
           "recipes/catalog_v3_lowloss_probes.yaml")
    assert g.data(cmdparse.commands(cmd)) == []


if __name__ == "__main__":
    test_arm_recipe(); test_eval_mode_skips_train_recipe_unless_sigma_stage(); test_chained_on_prebuild_passes_without_read(); test_refused_command_keeps_its_pick_unit()
    test_refused_submit_returns_its_pick_unit(); test_reserve_then_spend(); test_reserve_concurrent()
    print("ok")

