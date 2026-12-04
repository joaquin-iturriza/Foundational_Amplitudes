"""sweep/widen_lr.widen_config on a hand window (scratch) and an lr_law window (fine-tune): new bounds, first window
kept as '# widened from' (read back by edge_trials.window), lr_law.applied survives apply_lr_law, n_trials set."""
import os, sys
import yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sweep.widen_lr import widen_config  # noqa: E402
from sweep.lr_law import apply_lr_law  # noqa: E402

HAND = "n_trials: 8\nfidelity_schedule:\n  t_steps:\n  - 2816\nsearch_space:\n- name: training.lr\n  type: float_log\n" \
       "  low: 0.001\n  high: 0.01\n- name: training.batchsize\n  type: categorical\n  choices: ['12']\n"
LAW = "n_trials: 8\nfidelity_schedule:\n  t_steps:\n  - 16000\nfixed_params:\n  fine_tune.lr_scale: 1.0\n" \
      "search_space:\n- name: training.lr\n  type: float_log\n- name: training.batchsize\n  type: categorical\n" \
      "  choices: ['78']\nlr_law:\n  setting: fine-tune\n  d_train: 10000\n"


def test_widen_config():
    for text, first in ((HAND, None), (LAW, (1e-3, 1e-2))):
        once = widen_config(text, 1e-4, 0.05, 16, first=first)
        twice = widen_config(once, 2e-4, 0.04, 16)                     # a second widening keeps the first window
        assert "low: 0.0002  # widened from 0.001\n" in twice and "high: 0.04  # widened from 0.01\n" in twice, twice
        new = yaml.safe_load(twice)
        assert new["n_trials"] == 16
        lr = next(e for e in apply_lr_law(new)["search_space"] if e["name"] == "training.lr")
        assert (lr["low"], lr["high"]) == (2e-4, 0.04)                 # the law does not reset a widened window


if __name__ == "__main__":
    test_widen_config(); print("ok")
