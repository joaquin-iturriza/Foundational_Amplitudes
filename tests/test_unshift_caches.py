"""unshift_pools.caches lists a memmap key only when a shifted entry's identity in it carries a recipe id no corrected
pool has (Jean Zay's cache fec6993b, built on CC's corrected copies, was listed and would have been deleted by
delete_debris mmap_shifted)."""
import json, os, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import unshift_pools as U


def test_caches_skips_corrected_key(monkeypatch=None):
    d = tempfile.mkdtemp()
    os.environ["SCRATCH"] = d
    U._shifted_entries = lambda: {"a_nlo": ("a", 91.188)}
    for key, rid in (("good", "new1"), ("stale", "old1")):
        os.makedirs(os.path.join(d, "amp_mmap_cache", key))
        json.dump({"names": ["a_nlo", "tree"], "roles": ["train"], "pools": {"train": [[rid, 8, "x"], ["t", 8, "y"]]}},
                  open(os.path.join(d, "amp_mmap_cache", key, "key_doc.json"), "w"))
    rows = [{"recipe_id": "new1", "corrected": True}]
    got = {c["key"]: c for c in U.caches(rows)}
    assert set(got) == {"stale"} and got["stale"]["shifted"] == ["a_nlo"] and got["stale"]["n_corrected"] == 0


if __name__ == "__main__":
    test_caches_skips_corrected_key()
    print("ok")
