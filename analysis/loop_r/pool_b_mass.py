"""loop_r step 30: which one-loop pools of this site say the mass of the b inside their loops (tools/pool_physics.b_mass_of_pool,
from <pool>.recipe.json), the hand-made pools (no v4_ name) one line each, the catalogue's counted.
    site run ccin2p3 FA --item loop_r -- python3 analysis/loop_r/pool_b_mass.py"""
import collections
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import datagen  # noqa: E402
from tools.pool_physics import b_mass_of_pool  # noqa: E402

out, v4 = collections.defaultdict(collections.Counter), collections.Counter()
for d in dict.fromkeys([datagen.frozen_dir(), datagen.train_cache_dir()]):
    for side in glob.glob(os.path.join(d, "*_nlo*.npy.recipe.json")):
        p = side[:-len(".recipe.json")]
        if not os.path.exists(p):
            continue
        name = re.split(r"_[0-9.]+-[0-9.]+GeV", os.path.basename(p))[0]
        mb = b_mass_of_pool(p)
        if name.startswith("v4_"):
            v4[mb] += 1
        else:
            out[name][mb] += 1
for n in sorted(out):
    print("BMASS", n, dict(out[n]))
print("BMASS_V4", dict(v4), "DONE")
