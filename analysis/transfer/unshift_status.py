"""Where the D111 correction stands, from two saved site reads: CC's negative_pools_check.py output (one JSON line per
corrected one-loop pool, $SCRATCH/zz_unshift/negcheck.jsonl of ccj_343a259b6867) and Jean Zay's
tools/unshift_pools.py inventory (FA-jeanzay-1e93ef9a, its UNSHIFT_INV_JSON line). Prints one JSON object.
    python3 analysis/transfer/unshift_status.py"""
import json, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
neg = [json.loads(l) for l in open(os.path.join(D, "negcheck_cc.jsonl"))]
inv = json.load(open(os.path.join(D, "unshift_inventory_jeanzay.json")))
P = inv["pools"]
out = {
    "cc": {"pools": len(neg), "rows": sum(q["n"] for q in neg), "le0_now": sum(q["le0_now"] for q in neg),
           "pools_le0": sum(q["le0_now"] > 0 for q in neg), "le0_before": sum(q["le0_before"] for q in neg),
           "check_neg": sum(q.get("check_neg") or 0 for q in neg),
           "check_madloop_c0_neg": sum(q.get("check_madloop_c0_neg") or 0 for q in neg),
           "born_le0": sum(q["born_le0"] for q in neg),
           "le0_added": sum(q["le0_now"] - q["le0_before"] for q in neg),
           "check_neg_max_rel": float("%.2g" % max(q["check_neg_max_rel"] for q in neg if q.get("check_neg_max_rel") is not None))},
    "jz": {"pools": len(P), "rows": sum(p["rows"] for p in P), "uncorrected": sum(not p["corrected"] for p in P),
           "sidecar": sum(p["sidecar"] for p in P), "caches": len(inv["caches"]),
           "reader_recipes": len(inv["readers"]["runs"]), "reader_dirs": sum(len(v) for v in inv["readers"]["runs"].values())},
}
print(json.dumps(out))
