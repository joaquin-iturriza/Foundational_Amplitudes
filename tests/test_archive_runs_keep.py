"""scripts/archive_runs.sh --keep: a family's unkept trial dirs go to <family>_unkept.tar and are removed; the sweep dirs,
reruns, trials with a rerun, symlinks and listed trials stay (Jean Zay WORK file quota, 2026-12-09)."""
import os
import shutil
import subprocess
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_keep(tmp_path):
    pd = tmp_path / "co"
    (pd / "scripts").mkdir(parents=True)
    (pd / "sites").mkdir()
    shutil.copy(os.path.join(ROOT, "scripts", "archive_runs.sh"), pd / "scripts")
    (pd / "sites" / "activate.sh").write_text('export PROJECT_DIR="%s"\n' % pd)
    runs = pd / "runs"
    for sw in ("ho2_scr_uugg_n100", "ho2_scr_uugg_n1000"):
        for t in ("trial_0001", "trial_0002", "trial_0003", "trial_0003_rerunkbs43", "trial_0004"):
            (runs / sw / t / "models").mkdir(parents=True)
            (runs / sw / t / "out_0.log").write_text(t)
        (runs / sw / "trial_0005").symlink_to(tmp_path)          # a run dir on SCRATCH
    (runs / "ho2_scr_uuggx_n1" / "trial_0001").mkdir(parents=True)  # another family
    keep = tmp_path / "keep.txt"
    keep.write_text("runs/ho2_scr_uugg_n100/trial_0001\nruns/ho2_scr_uugg_n1000/trial_0004\n")
    dest = tmp_path / "store"
    r = subprocess.run(["bash", str(pd / "scripts" / "archive_runs.sh"), "--keep", str(keep), str(dest), "ho2_scr_uugg"],
                       capture_output=True, text=True, env={**os.environ, "CCORCH_PROJECT_DIR": str(pd), "STORE": str(tmp_path)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "originals removed" in r.stdout, r.stdout
    left = {os.path.relpath(os.path.join(a, d), runs) for a, ds, _ in os.walk(runs) for d in ds if "trial" in d}
    assert left == {"ho2_scr_uugg_n100/trial_0001", "ho2_scr_uugg_n100/trial_0003", "ho2_scr_uugg_n100/trial_0003_rerunkbs43",
                    "ho2_scr_uugg_n100/trial_0005", "ho2_scr_uugg_n1000/trial_0003",
                    "ho2_scr_uugg_n1000/trial_0003_rerunkbs43", "ho2_scr_uugg_n1000/trial_0004",
                    "ho2_scr_uugg_n1000/trial_0005", "ho2_scr_uuggx_n1/trial_0001"}, left
    with tarfile.open(dest / "ho2_scr_uugg_unkept.tar") as t:
        tops = {"/".join(n.split("/")[:2]) for n in t.getnames()}
    assert tops == {"ho2_scr_uugg_n100/trial_0002", "ho2_scr_uugg_n100/trial_0004",
                    "ho2_scr_uugg_n1000/trial_0001", "ho2_scr_uugg_n1000/trial_0002"}, tops


def test_exact_name_family(tmp_path):
    """A family given as one directory's exact name (jz_arch_fams_20261215.txt: diagms, pretrain25_lgatr) is archived,
    without taking a longer-named sibling (2026-12-15: every such family printed 'no directories')."""
    pd = tmp_path / "co"
    (pd / "scripts").mkdir(parents=True)
    (pd / "sites").mkdir()
    shutil.copy(os.path.join(ROOT, "scripts", "archive_runs.sh"), pd / "scripts")
    (pd / "sites" / "activate.sh").write_text('export PROJECT_DIR="%s"\n' % pd)
    runs = pd / "runs"
    for d in ("pretrain25_lgatr/trial_0001", "pretrain25_lgatrx/trial_0001", "diagms/trial_0001"):
        (runs / d).mkdir(parents=True)
        (runs / d / "out_0.log").write_text(d)
    dest = tmp_path / "store"
    r = subprocess.run(["bash", str(pd / "scripts" / "archive_runs.sh"), str(dest), "pretrain25_lgatr", "diagms"],
                       capture_output=True, text=True, env={**os.environ, "CCORCH_PROJECT_DIR": str(pd), "STORE": str(tmp_path)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(os.listdir(runs)) == ["pretrain25_lgatrx"], r.stdout
    with tarfile.open(dest / "pretrain25_lgatr.tar") as t:
        assert {n.split("/")[0] for n in t.getnames()} == {"pretrain25_lgatr"}
    assert (dest / "diagms.tar").exists()
