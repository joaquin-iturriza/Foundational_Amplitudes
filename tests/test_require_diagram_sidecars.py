"""A run with off-shellness inputs refuses a process without a diagram sidecar (plan loop_transfer_uudd 2026-12-07:
CC lacked uubar_ddbarg_qcdborn_nlo.diagrams.json, so its rebuilds ran with masks 0/1 where Jean Zay trained with 1/1)."""
import os
import sys
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import AmplitudeExperiment  # noqa: E402


def _fake(tmp_path):
    return SimpleNamespace(cfg=OmegaConf.create({"model": {"diagrams_dir": str(tmp_path)}}),
                           _resolve_diagram_path=lambda d, n: AmplitudeExperiment._resolve_diagram_path(
                               SimpleNamespace(), d, n))


def test_missing_sidecar_refused(tmp_path):
    (tmp_path / "ee_ddg_nlo.diagrams.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="uubar_ddbarg_qcdborn_nlo"):
        AmplitudeExperiment._require_diagram_sidecars(_fake(tmp_path), ["ee_ddg_nlo", "uubar_ddbarg_qcdborn_nlo"])


def test_all_present_passes(tmp_path):
    for n in ("ee_ddg_nlo", "uubar_ddbarg_qcdborn_nlo"):
        (tmp_path / f"{n}.diagrams.json").write_text("{}")
    AmplitudeExperiment._require_diagram_sidecars(_fake(tmp_path), ["ee_ddg_nlo", "uubar_ddbarg_qcdborn_nlo"])
