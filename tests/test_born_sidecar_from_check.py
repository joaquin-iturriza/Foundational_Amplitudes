"""tools/born_sidecar_from_check.py: a check whose rows pair writes the sidecar; one off the pool's rows refuses.
    python tests/test_born_sidecar_from_check.py
"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import born_sidecar_from_check as B  # noqa: E402

d = tempfile.mkdtemp(); rng = np.random.default_rng(0)
pool = os.path.join(d, "p_test_amplitudes.npy"); rows = rng.uniform(1, 10, (200, 21)); rows[:, -1] = 10 ** rng.uniform(-8, 2, 200)
np.save(pool, rows)
value = rows[:, -1] * (1 + 1e-14); value[3] *= 1 + 0.02     # one MadLoop-rescued row
born = rng.uniform(1, 2, 200)
np.savez(os.path.join(d, "ok.npz"), idx=np.arange(200), rc_ok=np.ones(200, bool), born=born, stored=rows[:, -1], value=value)
B.write(pool, os.path.join(d, "ok.npz"))
assert np.array_equal(np.load(pool[:-4] + ".born.npy"), born)
np.savez(os.path.join(d, "off.npz"), idx=np.arange(200), rc_ok=np.ones(200, bool), born=born, stored=rows[:, -1],
         value=np.roll(rows[:, -1], 1))                       # another event's V: the rows do not pair
try:
    B.write(pool, os.path.join(d, "off.npz")); raise SystemExit("unpaired rows must refuse")
except AssertionError as e:
    assert "do not pair" in str(e), e
print("OK")
