"""ft_edge reread.py reads the attempt a requeued trial's search observed: the finished _r<k> (sigma_stage written) with
the highest k, never a failed attempt copied from another site (step 7 t t~, 2026-12-14: trial_1864_r1 from Jean Zay
failed beside CC's finished trial_1864; trial_1877_r2 finished on Jean Zay)."""
import importlib.util, os, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("ftedge_reread", os.path.join(R, "analysis", "ft_edge", "reread.py"))
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)


def test_last_attempt(tmp_path):
    b = str(tmp_path / "trial_1877")
    for x in ("", "_r1", "_r2"):
        os.makedirs(b + x)
    os.makedirs(b + "_r2/sigma_stage")
    assert rr.last_attempt(b) == b + "_r2"
    c = str(tmp_path / "trial_1864")
    os.makedirs(c + "/sigma_stage"); os.makedirs(c + "_r1/models")
    assert rr.last_attempt(c) == c
    e = str(tmp_path / "trial_0001"); os.makedirs(e)
    assert rr.last_attempt(e) == e


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
