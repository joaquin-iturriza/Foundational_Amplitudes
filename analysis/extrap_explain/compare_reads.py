"""Old against new summary of a copy/legs readout (step 6 re-read with the training node's Laplacian basis).
    python analysis/extrap_explain/compare_reads.py <git ref> data/legs_test.json [block]   -> one line per (network|set, quantity) that moved
Every numeric field of the block (default 'summary'; copy_test.json: 'pairs') of the git ref's file against the working copy's;
moves above 2% are listed."""
import json, os, subprocess, sys

ref, rel = sys.argv[1], sys.argv[2]
block = sys.argv[3] if len(sys.argv) > 3 else "summary"
here = os.path.dirname(os.path.abspath(__file__))
old = json.loads(subprocess.check_output(["git", "show", f"{ref}:analysis/extrap_explain/{rel}"], cwd=here))
new = json.load(open(os.path.join(here, rel)))
rows = []
for k in sorted(set(old[block]) | set(new[block])):
    o, n = old[block].get(k, {}), new[block].get(k, {})
    for q in sorted(set(o) | set(n)):
        a, b = o.get(q), n.get(q)
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))) or isinstance(a, bool):
            if a != b and not isinstance(a, list):
                rows.append((k, q, a, b, None))
            continue
        rel_ch = abs(b - a) / max(abs(a), 1e-12)
        rows.append((k, q, a, b, rel_ch))
moved = [r for r in rows if r[4] is None or r[4] > 0.02]
print(f"COMPARE {rel} {ref} -> working: {len(rows)} summary values, {len(moved)} moved > 2%")
for k, q, a, b, r in moved:
    print(f"  {k:40s} {q:28s} {a} -> {b}" + ("" if r is None else f"  ({100 * r:.0f}%)"))
