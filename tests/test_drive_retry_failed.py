"""drive.py --retry-failed: a failed trial whose run id or error matches is requeued with its penalty removed;
others keep theirs; lost ones only under --retry-lost."""
import sys, types, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import drive


def _sweep():
    alg = types.SimpleNamespace(observations={1: {"c": 9.0}, 2: {"c": 9.0}, 3: {"c": 9.0}, 4: {"c": 9.0}}, diverged_configs={1, 2, 3, 4})
    smp = types.SimpleNamespace(algorithm=alg, _in_flight=set(), _to_combo=lambda t: "c", _eval_order=[(1, "c"), (2, "c"), (3, "c"), (4, "c")],
                                _val_loss_history={1: {"c": 9.0}, 2: {"c": 9.0}, 3: {"c": 9.0}, 4: {"c": 9.0}})
    trials = {"0": dict(idx=0, hp_idx=1, t_steps=10, status="failed", rid="FA-x-aaa", error="run.py exited 1"),
              "1": dict(idx=1, hp_idx=2, t_steps=10, status="failed", rid="FA-x-bbb", error="diverged"),
              "2": dict(idx=2, hp_idx=3, t_steps=10, status="lost", rid="FA-x-ccc", error=""),
              "3": dict(idx=3, hp_idx=4, t_steps=10, status="failed", rid="FA-x-ddd", error="run.py exited with code 1",
                        cause="RuntimeError: sigma stage changed more than the sigma rows ...")}
    s = types.SimpleNamespace(sampler=smp, st={"trials": trials}, name="t", save=lambda: None)
    s.trials = lambda *st: [t for t in trials.values() if not st or t["status"] in st]
    return s


def test_retry_failed_matches_only():
    s = _sweep()
    drive.Sweep.requeue_lost(s, False, "aaa")
    st = {t["idx"]: t["status"] for t in s.st["trials"].values()}
    assert st == {0: "retry", 1: "failed", 2: "lost", 3: "failed"}
    assert 1 not in s.sampler.algorithm.observations and 2 in s.sampler.algorithm.observations
    assert s.sampler._eval_order == [(2, "c"), (3, "c"), (4, "c")]


def test_recollect_and_retry_lost_by_id():
    s = _sweep()
    drive.Sweep.requeue_lost(s, False, "ccc", "aaa")      # retry the lost one by id, recollect the failed one
    st = {t["idx"]: t["status"] for t in s.st["trials"].values()}
    assert st == {0: "submitted", 1: "failed", 2: "retry", 3: "failed"}
    assert s.sampler._in_flight == {1} and "error" not in s.st["trials"]["0"] and s.st["trials"]["0"]["lost_runs"] == []
    assert 1 not in s.sampler.algorithm.observations and 3 not in s.sampler.algorithm.observations


def test_retry_failed_and_recollect_match_the_cause():
    # the run's exit message ("exited with code 1") names nothing; only the failure's cause says it was the sigma stage
    for args in ((False, "sigma stage changed"), (False, None, "sigma stage changed")):
        s = _sweep()
        drive.Sweep.requeue_lost(s, *args)
        st = {t["idx"]: t["status"] for t in s.st["trials"].values()}
        assert st == {0: "failed", 1: "failed", 2: "lost", 3: "retry" if len(args) == 2 else "submitted"}
        assert 4 not in s.sampler.algorithm.observations and 3 in s.sampler.algorithm.observations


def test_lost_wave_holds_the_next():
    trials = {str(i): dict(idx=i, status=st) for i, st in enumerate(["observed", "failed", "lost"])}
    s = types.SimpleNamespace(st={"trials": trials}, waves=[3, 2], n_trials=5)
    s.trials = lambda *st: [t for t in trials.values() if not st or t["status"] in st]
    s.issued = lambda: len(trials)
    s.finished = lambda: len(s.trials("observed", "failed", "lost"))
    assert drive.Sweep.may_issue(s, 0) == 0          # the lost trial of wave 1 holds wave 2
    trials["2"]["status"] = "observed"
    assert drive.Sweep.may_issue(s, 0) == 2


if __name__ == "__main__":
    test_retry_failed_matches_only(); test_recollect_and_retry_lost_by_id(); test_retry_failed_and_recollect_match_the_cause(); test_lost_wave_holds_the_next(); print("ok")
