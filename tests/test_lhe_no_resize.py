"""CC 2026-12-15: prebuild_recipes -> build_lhe_pp replaced five 100000-row dc_ train_lhe pools by n_train-row ones
(datagen's size refusal sat only on datagen's own path). build_lhe_pp now refuses before MadEvent runs."""
import json, os, sys
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mg5_pipeline_final as mg  # noqa: E402


def test_build_lhe_pp_refuses_other_size(tmp_path):
    out = str(tmp_path / "dc_x_13000-13000GeV_train_lhe_amplitudes.npy")
    np.save(out, np.zeros((100, 3)))
    json.dump({"n_events": 100}, open(out + ".recipe.json", "w"))
    rec = {"process": "dc_x", "mode": "lhe_pp", "seed": 42, "n_events": 13, "lhe": {"iseed": 1, "n_requested": 200}}
    with mock.patch.dict(mg.PROCESSES, {"dc_x": {"lhe": {}}}), \
            mock.patch.object(mg, "lhe_prepare", side_effect=AssertionError("MadEvent must not run")):
        with pytest.raises(RuntimeError, match="never overwritten"):
            mg.build_lhe_pp("dc_x", [(rec, out)])
    assert len(np.load(out)) == 100


if __name__ == "__main__":
    import tempfile, pathlib
    test_build_lhe_pp_refuses_other_size(pathlib.Path(tempfile.mkdtemp())); print("ok")
