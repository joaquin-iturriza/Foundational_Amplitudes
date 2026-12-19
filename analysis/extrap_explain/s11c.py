#!/usr/bin/env python3
"""extrap_explain step 11c (step11_copy_design.txt "Step 11c"): the copy test on the kinematic distributions of the
t t~ H + X targets, on their MadEvent test pools.
    python analysis/extrap_explain/s11c.py pools   (site, CPU) each target's MadEvent pool and its shape
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), HERE]

# the 19 t t~ H + X targets (data/s4b_copy_read.json, family tth) -> their MadEvent unweighted test pool
# (recipes/catalog_v4_{pp,ee}_test.yaml; dc_gg_ttxh's own pool is MadEvent)
POOLS = {"dc_gg_ttxh": "dc_gg_ttxh", "v4_ddx_ahttx": "pp13v4_ddx_ahttx", "v4_ddx_ghttx": "pp13v4_ddx_ghttx",
         "v4_ddx_httx": "pp13v4_ddx_httx", "v4_ddx_httxz": "pp13v4_ddx_httxz", "v4_dg_dhttx": "pp13v4_dg_dhttx",
         "v4_epem_ahttx": "ee4_epem_ahttx", "v4_epem_ghttx": "ee4_epem_ghttx", "v4_epem_httx": "ee4_epem_httx",
         "v4_epem_httxz": "ee4_epem_httxz", "v4_gg_ahttx": "pp13_gg_ahttx", "v4_gg_ghttx": "pp13_gg_ghttx",
         "v4_gg_httx": "pp13_gg_httx", "v4_gg_httxz": "pp13_gg_httxz", "v4_udx_httxwp": "pp13v4_udx_httxwp",
         "v4_ug_httxu": "pp13v4_ug_httxu", "v4_uux_ahttx": "pp13v4_uux_ahttx", "v4_uux_ghttx": "pp13v4_uux_ghttx",
         "v4_uux_httxz": "pp13v4_uux_httxz"}


def pools():
    import numpy as np
    from common.readers import find_pool
    for t, n in POOLS.items():
        f = find_pool(n, role="test")
        print("S11C_POOL", t, n, f, f and np.load(f, mmap_mode="r").shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pools"])
    {"pools": pools}[ap.parse_args().cmd]()
