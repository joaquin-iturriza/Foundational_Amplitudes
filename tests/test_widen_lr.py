"""sweep/widen_lr.widen_config on a scratch config (hand window) and a fine-tune config (lr_law window)."""
import os, sys
import yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sweep.widen_lr import widen_config  # noqa: E402
from sweep.lr_law import apply_lr_law  # noqa: E402


def _cfg(name):
    return open(os.path.join(ROOT, "sweep", f"sweep_config_{name}.yaml")).read()


def test_widen_config():
    for name in ["ltumk_shstd_scrvb_uubar_ddbar_qcdborn_nlo_d4", "ltumk_shstd_ftTLvb16k_gg_ttbar_nlo_d8"]:
        new = yaml.safe_load(widen_config(widen_config(_cfg(name), 1e-4, 0.05, 16), 2e-4, 0.04, 16))   # twice: idempotent shape
        lr = next(e for e in new["search_space"] if e["name"] == "training.lr")
        assert (lr["low"], lr["high"]) == (2e-4, 0.04) and new["n_trials"] == 16
        if "lr_law" in new:
            assert new["lr_law"]["applied"] == [2e-4, 0.04]
            new.setdefault("fidelity_schedule", {"t_steps": [16000]})
            lr2 = next(e for e in apply_lr_law(new)["search_space"] if e["name"] == "training.lr")
            assert (lr2["low"], lr2["high"]) == (2e-4, 0.04)     # the law no longer resets the widened window


if __name__ == "__main__":
    test_widen_config(); print("ok")
