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


def test_scratch(tmp_path):
    """--scratch: every trial dir under $SCRATCH/runs/<dir> and every $SCRATCH/zz_delta/<dir>__* go to
    <dir>_scratch.tar, linked from runs/ or not (an archive of runs/<dir> removed the links); nothing is removed; a
    WORK trial, a link elsewhere and another dir's zz_delta stay out; a later run tars only new dirs; a dangling link
    or a missing dir makes the job exit 1 after ARCHIVE_SCRATCH_DONE; a misplaced option is refused."""
    pd, scr = tmp_path / "co", tmp_path / "scratch"
    (pd / "scripts").mkdir(parents=True)
    (pd / "sites").mkdir()
    shutil.copy(os.path.join(ROOT, "scripts", "archive_runs.sh"), pd / "scripts")
    (pd / "sites" / "activate.sh").write_text('export PROJECT_DIR="%s" SCRATCH="%s" STORE="%s"\n' % (pd, scr, tmp_path))
    fam = "ho2_scr_uugg_n100"
    (pd / "runs" / fam / "trial_0001" / "models").mkdir(parents=True)              # a WORK trial
    for t in ("trial_0001_rerunkbs42", "trial_0001_rerunkbs43"):
        (scr / "runs" / fam / t / "models").mkdir(parents=True)
        (scr / "runs" / fam / t / "result.json").write_text(t)
        (pd / "runs" / fam / t).symlink_to(scr / "runs" / fam / t)
    (scr / "zz_delta" / (fam + "__trial_0001_rerunkbs42")).mkdir(parents=True)
    (scr / "zz_delta" / (fam + "__trial_0001_rerunkbs42") / "delta.npz").write_text("d")
    (scr / "runs" / fam / "trial_0003_rerunkbs42").mkdir()                     # its link went with runs/<dir>
    (scr / "zz_delta" / (fam + "0__trial_0001")).mkdir()                        # another dir (..._n1000)
    gone = "ho2_ftT_qqtt_n100"                                                   # runs/<dir> archived, links gone
    (scr / "runs" / gone / "trial_0007_rerunfbs42").mkdir(parents=True)
    (scr / "zz_delta" / (gone + "__trial_0007_rerun42")).mkdir()
    (pd / "runs" / fam / "elsewhere").symlink_to(tmp_path)
    store = tmp_path / "store"

    def run(*args):
        return subprocess.run(["bash", str(pd / "scripts" / "archive_runs.sh"), *args], capture_output=True,
                              text=True, env={**os.environ, "CCORCH_PROJECT_DIR": str(pd)})
    r = run("--scratch", str(store), fam, gone)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.splitlines()[-1] == "ARCHIVE_SCRATCH_DONE ok=2 failed=0 dangling=0"
    with tarfile.open(store / (gone + "_scratch.tar")) as tf:
        assert set(tf.getnames()) == {"runs/%s/trial_0007_rerunfbs42" % gone, "zz_delta/%s__trial_0007_rerun42" % gone}
    with tarfile.open(store / (fam + "_scratch.tar")) as tf:
        names = set(tf.getnames())
    want = {"runs/%s/trial_0001_rerunkbs4%d%s" % (fam, s, x) for s in (2, 3) for x in ("", "/models", "/result.json")}
    want |= {"zz_delta/%s__trial_0001_rerunkbs42%s" % (fam, x) for x in ("", "/delta.npz")}
    want |= {"runs/%s/trial_0003_rerunkbs42" % fam}
    assert names == want
    assert (scr / "runs" / fam / "trial_0001_rerunkbs42" / "result.json").exists()
    assert (pd / "runs" / fam / "trial_0001_rerunkbs42").is_symlink() and (pd / "runs" / fam / "trial_0001").is_dir()
    r = run("--scratch", str(store), fam)                       # again, nothing new
    assert r.returncode == 0 and "already in" in r.stdout and len(list(store.glob(fam + "*.tar"))) == 1
    t = "trial_0002_rerunkbs42"                                  # a rerun landing after the first archive
    (scr / "runs" / fam / t).mkdir()
    (scr / "runs" / fam / t / "result.json").write_text(t)
    (pd / "runs" / fam / t).symlink_to(scr / "runs" / fam / t)
    (scr / "zz_delta" / (fam + "__" + t + "_zs")).mkdir()
    (pd / "runs" / fam / "trial_0001_rerunkbs44").symlink_to(scr / "runs" / fam / "gone")  # purged
    r = run("--scratch", str(store), fam, "no_such_dir")
    assert r.returncode == 1 and "dangling link" in r.stderr
    assert r.stdout.splitlines()[-1] == "ARCHIVE_SCRATCH_DONE ok=1 failed=1 dangling=1"
    (new,) = [a for a in store.glob(fam + "_scratch_*.tar")]
    with tarfile.open(new) as tf:
        assert set(tf.getnames()) == {"runs/%s/%s" % (fam, t), "runs/%s/%s/result.json" % (fam, t),
                                      "zz_delta/%s__%s_zs" % (fam, t)}
    assert run("--scratch", "--auto", str(store), fam).returncode == 2
    assert run("--auto", "--scratch", str(store), fam).returncode == 2   # misordered: refused, nothing removed
    assert (pd / "runs" / fam / "trial_0001").is_dir()
