"""submit_guard: a site-bound CPU maintenance script is no placement choice; any other script still is."""
import _tmpdir  # noqa: F401
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import submit_guard as g  # noqa: E402


def test_site_bound_skipped():
    assert g.named_submissions("site submit lxplus FA scripts/job_delete_debris.sh --item cc_disk") == []
    assert g.named_submissions("site submit lxplus FA scripts/job_disk_inventory.sh") == []
    assert g.named_submissions("site submit lxplus FA scripts/job_catalog_v3_short.sh") == [("lxplus", "FA")]


def test_cpu_job_needs_no_pick_gpu_job_does():
    assert g.named_submissions("site submit lxplus FA scripts/prebuild_recipes.sh") == []
    assert g.named_submissions("site submit lxplus FA scripts/prebuild_recipes.sh --hdr=--gres=gpu:1") == [("lxplus", "FA")]
    assert g.named_submissions("site submit lxplus FA scripts/job_catalog_v3_short.sh") == [("lxplus", "FA")]
