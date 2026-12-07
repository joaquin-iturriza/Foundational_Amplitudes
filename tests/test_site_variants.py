"""Jean Zay's GPU-model variants (sites.yaml cluster.variants): the choice by --gpu-min-mem / sooner start,
in `site submit` (~/.local/bin/site, outside git: skipped when absent) and in sweep_manager's path (siteconf.variant_flags)."""
import importlib.machinery
import importlib.util
import os
import _tmpdir  # noqa: F401
import pytest
import siteconf

VS = {"v100": {"partition": "gpu_p2,gpu_p13", "account": "itg@v100", "gpu_mem": "16G"},
      "a100": {"partition": "gpu_p5", "account": "itg@a100", "constraint": "a100", "gpu_mem": "80G", "exclude": "jean-zay-iam46"}}
HDR = "#!/bin/bash\n#SBATCH --gres=gpu:1\n#SBATCH --time=04:30:00\n#SBATCH --cpus-per-task=8\n"


def _flags(text, v100_first=True):
    saved = dict(siteconf.CLUSTER); siteconf._VARIANT_CHOICE.clear()
    try:
        siteconf.CLUSTER["variants"] = VS
        soon = lambda f: (1 if v100_first else 2) if "--account=itg@v100" in f else (2 if v100_first else 1)
        return siteconf.variant_flags(text, estimate=soon)
    finally:
        siteconf.CLUSTER.clear(); siteconf.CLUSTER.update(saved)


def test_header_renders_both_variants_in_flags():
    v = _flags(HDR)
    assert v == ["--partition=gpu_p2,gpu_p13", "--account=itg@v100"]
    a = _flags(HDR, v100_first=False)
    assert a == ["--partition=gpu_p5", "--account=itg@a100", "-C", "a100", "--exclude=jean-zay-iam46"]


def test_min_mem_keeps_a100_and_variant_is_no_job_key():
    assert "--account=itg@a100" in _flags(HDR + "# gpu-min-mem: 40G\n")
    assert "--account=itg@v100" in _flags(HDR + "# variant: a100\n")   # no way to pin a GPU model
    assert "variant" not in siteconf.JOB_KEYS


def test_cpu_job_gets_no_flags():
    assert _flags("#!/bin/bash\n#SBATCH --cpus-per-task=2\n") == []


def test_slurm_header_carries_job_demands():
    h = siteconf.slurm_header({"gpu_min_mem": "40G"}, "t", "o", "e")
    assert "# gpu-min-mem: 40G" in h


SITE = os.path.expanduser("~/.local/bin/site")


@pytest.mark.skipif(not os.path.exists(SITE), reason="site tool not installed")
def test_site_pinned_and_min_mem():
    ld = importlib.machinery.SourceFileLoader("site_mod", SITE)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_mod", ld)); ld.exec_module(m)
    pr = {"local": os.getcwd()}   # sites/sites.yaml of this checkout
    assert set(m.site_variants(pr, "jeanzay")) == {"v100", "a100"}

    class A: site = "jeanzay"
    sc = {"scheduler": "slurm"}
    h = {"--gres": "gpu:1", m.GPU_MIN_MEM: "40G"}
    assert m.choose_variant(A, sc, pr, h) == "a100"


@pytest.mark.skipif(not os.path.exists(SITE), reason="site tool not installed")
def test_submit_refuses_time_over_qos_max():
    ld = importlib.machinery.SourceFileLoader("site_mod", SITE)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_mod", ld)); ld.exec_module(m)
    pr = {"local": os.getcwd()}
    ok = {"--gres": "gpu:1", "--time": "20:00:00"}
    m.check_max_time(pr, "jeanzay", "a100", ok)
    m.check_max_time(pr, "jeanzay", "v100", dict(ok, **{"--time": "19:59:00"}))
    for v in ("a100", "v100"):
        with pytest.raises(SystemExit):
            m.check_max_time(pr, "jeanzay", v, {"--gres": "gpu:1", "--time": "24:00:00"})


if __name__ == "__main__":
    test_header_renders_both_variants_in_flags(); test_min_mem_keeps_a100_and_variant_is_no_job_key(); test_slurm_header_carries_job_demands(); print("ok")
