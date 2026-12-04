import subprocess, sys


def test_set_without_family_refused():
    r = subprocess.run([sys.executable, "sweep/gen_transfer_pilot.py", "--set", "a.b=1"], capture_output=True, text=True)
    assert r.returncode != 0 and "--set needs --family" in r.stderr


def test_canonical_cells_refuse_propagator_stack():
    r = subprocess.run([sys.executable, "sweep/gen_transfer_pilot.py", "--canonical", "--family", "zz"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--bw-off" in r.stderr


def test_canonical_scratch_window_spans_the_batch_choices():
    sys.path.insert(0, "sweep"); sys.path.insert(0, ".")
    import gen_transfer_pilot as g
    from sweep.lr_law import lr_centre
    lr, law = g.canon_lr("scratch", 8000, 8, g.batch_space(8) and [g.batch_space(8)])
    assert law is None and lr["low"] == float(f"{lr_centre('scratch', 8000, 10000, batchsize=78, n_processes=1) / 3:.4g}")
    assert lr["high"] == float(f"{3 * lr_centre('scratch', 8000, 10000, batchsize=5000, n_processes=1):.4g}")
    assert g.canon_lr("fine-tune", 2816, 4)[1] == {"setting": "fine-tune", "d_train": 100}


def test_fixed_lr_is_the_law_centre_at_the_loader_batch():
    sys.path.insert(0, "sweep"); sys.path.insert(0, ".")
    import gen_transfer_pilot as g
    from sweep.lr_law import lr_centre
    g.FIXED.setdefault("training.batchsize", 16384)
    assert g.fixed_lr("scratch", 2816, 4) == float(f"{lr_centre('scratch', 2816, 100, batchsize=50, n_processes=1):.3g}")
    assert g.fixed_lr("fine-tune", 16000, 8) == float(f"{lr_centre('fine-tune', 16000, 10000):.3g}")


if __name__ == "__main__":
    test_set_without_family_refused()
    test_canonical_cells_refuse_propagator_stack()
    test_canonical_scratch_window_spans_the_batch_choices()
    test_fixed_lr_is_the_law_centre_at_the_loader_batch()
