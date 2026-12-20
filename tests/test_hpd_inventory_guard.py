"""hp_defaults' guard: a tracked output made from another inventory is not remade (replays 2026-12-15, when
lr_batch.py rewrote the folded excluded.json from the committed pre-fold inventory)."""
import json, os, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "hp_defaults"))
import lr_figs as L


def _setup(tmp_path, monkeypatch, n_inv, stamps):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "inventory.json").write_text(json.dumps([{}] * n_inv))
    (tmp_path / "data" / "inventory_stamps.json").write_text(json.dumps(stamps))
    monkeypatch.setattr(L, "HERE", str(tmp_path))
    monkeypatch.setattr(L, "STAMPS", str(tmp_path / "data" / "inventory_stamps.json"))
    monkeypatch.delenv("HPD_RESTAMP", raising=False)


def test_refuses_other_inventory(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, 4734, {"excluded.json": 5189, "outliers.json": 4734})
    with pytest.raises(SystemExit, match="excluded.json"):
        L.guard("excluded.json", "outliers.json")
    assert json.loads((tmp_path / "data" / "inventory_stamps.json").read_text())["excluded.json"] == 5189


def test_same_inventory_and_restamp(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, 4734, {"lr_rules.json": 4734})
    L.guard("lr_rules.json", "new.json")
    st = json.loads((tmp_path / "data" / "inventory_stamps.json").read_text())
    assert st == {"lr_rules.json": 4734, "new.json": 4734}
    monkeypatch.setenv("HPD_RESTAMP", "1")
    st["lr_rules.json"] = 5189
    (tmp_path / "data" / "inventory_stamps.json").write_text(json.dumps(st))
    L.guard("lr_rules.json")
    assert json.loads((tmp_path / "data" / "inventory_stamps.json").read_text())["lr_rules.json"] == 4734
