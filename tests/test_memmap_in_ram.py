"""data_mmap._to_ram (data.memmap_in_ram): the batch maps are copied into memory when they fit the job's memory, left
as maps when they do not, and a copied map gathers the same rows (fg_preproc: FA-jeanzay-9aa30e7e stalled on Lustre
page faults)."""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data_mmap


def _src(tmp_path):
    src = types.SimpleNamespace(osh=None, alp=None)
    for n, shape in (("mom", (50, 4)), ("pdg", (50,)), ("rs", (10,)), ("evp", (10,))):
        np.save(tmp_path / f"{n}.npy", np.arange(np.prod(shape), dtype=np.float64).reshape(shape))
        setattr(src, n, data_mmap._open(str(tmp_path), n))
    return src


def test_copied_when_it_fits(tmp_path, monkeypatch):
    src = _src(tmp_path)
    ref = np.asarray(src.mom[[3, 7, 41]]).copy()
    monkeypatch.setattr(data_mmap, "_job_mem_bytes", lambda: 1 << 50)
    assert data_mmap._to_ram(src)
    assert not any(isinstance(getattr(src, n), np.memmap) for n in ("mom", "pdg", "rs", "evp"))
    assert np.array_equal(src.mom[[3, 7, 41]], ref)
    assert data_mmap._to_ram(src)          # a second call: nothing left to copy


def test_left_as_maps_when_it_does_not_fit(tmp_path, monkeypatch):
    src = _src(tmp_path)
    monkeypatch.setattr(data_mmap, "_job_mem_bytes", lambda: 1 << 20)
    assert not data_mmap._to_ram(src)
    assert isinstance(src.mom, np.memmap)


def test_fit_counts_one_copy_per_local_rank(tmp_path, monkeypatch):
    src = _src(tmp_path)
    need = sum(getattr(src, n).nbytes for n in ("mom", "pdg", "rs", "evp"))
    monkeypatch.setattr(data_mmap, "_job_mem_bytes", lambda: data_mmap._rss_bytes() + data_mmap.RAM_MARGIN + 2 * need)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert data_mmap._to_ram(_src(tmp_path))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert not data_mmap._to_ram(src)      # four copies no longer fit


def test_cgroup_limit_readable():
    lim = data_mmap._cgroup_mem_bytes()
    assert lim is None or lim > 0
