"""EVAL_MED's per-process median of |log|pred| - log|true|| (tools/eval_best_val.med_log_ratio)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))


def test_med_log_ratio():
    from eval_best_val import med_log_ratio
    t = np.array([1.0, 2.0, 4.0, -3.0, 5.0])
    p = np.array([np.e, 2.0, 4.0 * np.e ** 2, -3.0 * np.e, 5.0])
    z = {"raw_pred": p[:, None], "raw_truth": t[:, None], "process_id": np.array([0, 0, 0, 1, 1]), "names": np.array(["a", "b", "c"])}
    m = med_log_ratio(z)
    assert set(m) == {"a", "b"}          # a process with no events is left out
    assert np.isclose(m["a"], 1.0) and np.isclose(m["b"], 0.5)   # signed pool: |log|p| - log|t||


if __name__ == "__main__":
    test_med_log_ratio(); print("ok")
