"""resolve_target_keys: R off under data.target_over_born; a fine-tune keeps its parent's target keys."""
import _tmpdir  # noqa: F401
import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("torch")
from omegaconf import OmegaConf
from experiment import resolve_target_keys

R = dict(target_physics_factor=True, target_physics_orders=True, target_physics_antenna=True, target_physics_dim_ref="shat",
         target_physics_dim_only=True, target_physics_iden=True)


def cfg(vob=False, ft=None):
    return OmegaConf.create({"data": dict(R, target_over_born=vob), "fine_tune": ft or {}, "warm_start_idx": None})


def test_over_born_turns_r_off():
    c = cfg(vob=True)
    resolve_target_keys(c)
    assert not any(c.data[k] for k in R if k != "target_physics_dim_ref")


def test_plain_run_keeps_r():
    c = cfg()
    resolve_target_keys(c)
    assert all(c.data[k] == v for k, v in R.items())


def _parent(tmp_path, data):
    (tmp_path / "models").mkdir(exist_ok=True)
    OmegaConf.save({"data": data}, tmp_path / "config.yaml")
    return str(tmp_path / "models" / "best.pt")


def test_finetune_inherits_old_parent(tmp_path):
    c = cfg(ft={"pretrained_path": _parent(tmp_path, {"target_over_born": False})})   # parent predates the R keys
    resolve_target_keys(c)
    assert c.data.target_physics_factor is False and c.data.target_physics_antenna is False


def test_finetune_inherits_r_parent_and_own_keeps_run(tmp_path):
    pp = _parent(tmp_path, dict(R, target_physics_dim_ref="qperp"))
    c = cfg(ft={"pretrained_path": pp})
    resolve_target_keys(c)
    assert c.data.target_physics_dim_ref == "qperp"
    c = cfg(ft={"pretrained_path": _parent(tmp_path, {}), "target_stats": "own"})
    resolve_target_keys(c)
    assert c.data.target_physics_factor is True


def test_finetune_takes_parent_model_when_network_differs(tmp_path):
    from experiment import resolve_model_block
    (tmp_path / "models").mkdir(exist_ok=True)
    OmegaConf.save({"model": {"net": {"_target_": "models.lloca.LLOCAMuPTransformer", "num_heads": 8}}}, tmp_path / "config.yaml")
    ft = {"pretrained_path": str(tmp_path / "models" / "best.pt")}
    c = OmegaConf.create({"model": {"net": {"_target_": "models.lgatr_slim_mup.MuPLGATrSlim", "num_heads": 2}},
                          "fine_tune": ft, "warm_start_idx": None})
    resolve_model_block(c)
    assert c.model.net.num_heads == 8
    c = OmegaConf.create({"model": {"net": {"_target_": "models.lloca.LLOCAMuPTransformer", "num_heads": 16}},
                          "fine_tune": ft, "warm_start_idx": None})
    resolve_model_block(c)
    assert c.model.net.num_heads == 16
