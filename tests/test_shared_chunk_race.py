"""datagen.ensure_dataset lets one job build a pool: another job asking for the same pool waits on the lock and reads
the finished pool (Jean Zay eval_delta batch 2026-11-30: jobs building one train pool in a shared chunk dir lost
3 trials when the first to finalize removed it under the others)."""
import _tmpdir  # noqa: F401
import os, sys, tempfile, threading, time
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_waiter_reads_the_pool_the_holder_finished(monkeypatch):
    import datagen, mg5_pipeline_final as mg
    with tempfile.TemporaryDirectory() as d:
        rec = mg.variable_energy_recipe("ee_WW", 200.0, 1000.0, 6, role="train", seed=0)
        out = mg.recipe_output_path(rec, d)
        lock = os.path.join(d, f".chunks_{mg.recipe_id(rec)}.lock")
        open(lock, "w").close()                       # another job holds the pool
        monkeypatch.setattr(datagen, "ensure_backend", lambda p: None)
        monkeypatch.setattr(datagen, "gen_chunk", lambda t: pytest.fail("the waiter generated chunks"))
        threading.Timer(0.3, lambda: mg.write_recipe(out, dict(rec))).start()   # the holder finishes
        real_take = datagen._take_pool_lock
        monkeypatch.setattr(datagen, "_take_pool_lock", lambda *a: real_take(*a, poll_s=0.05))
        assert datagen.ensure_dataset("ee_WW", 200.0, 1000.0, 6, "train", 0, dest_dir=d) == out
        assert os.path.exists(lock)                   # the holder's lock is the holder's to remove


def test_stale_lock_is_taken_over(monkeypatch):
    import datagen
    with tempfile.TemporaryDirectory() as d:
        lock = os.path.join(d, "x.lock")
        open(lock, "w").close()
        old = time.time() - datagen.POOL_LOCK_STALE_S - 10
        os.utime(lock, (old, old))
        assert datagen._take_pool_lock(lock, os.path.join(d, "pool.npy"), "id", poll_s=0.01)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
