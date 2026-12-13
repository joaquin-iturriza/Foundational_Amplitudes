#!/usr/bin/env python3
"""What each cc_disk deletion pass freed on CC's /sps/lpnhe (2026-11-25 to 2026-11-28), from the passes' own outputs
saved in analysis/storage/data/cc_disk_2026-11/: per pass the GiB its log or manifest lists as deleted (apparent bytes)
and df's used (or free) MiB before and after, as GiB. The zero-shot prediction passes (D605, D606) were run by the CC
prune pass (scripts/prune_site.sh, preds class of tools/delete_debris.py); their df comes from the jobs that ran just
before and after (the dry runs, the deletion job that found nothing left).
    python3 analysis/storage/cc_disk_freed.py
The second pass (2026-12-01 to 2026-12-06, data/cc_disk_2026-12/) adds under "dec": per deletion the GiB its log lists
as deleted and the free GiB of the df lines just before and after it; the Jean Zay sweep archive's files (the jobs'
"originals removed" lines) and its WORK file quota before and after.
"""
import json, os, re

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cc_disk_2026-11")
DF = re.compile(r"/sps/lpnhe\s+(\d+)\s+(\d+)\s+(\d+)\s")
GIB = re.compile(r"^(?:deleted \w+: \d+ entries, |CATFT listed \d+ model files, )([0-9.]+) GiB", re.M)


def text(f):
    return open(os.path.join(D, f), errors="replace").read()


def dfs(f):
    """(used MiB, free MiB) of each df line of a pass's output, in order"""
    return [(int(m.group(2)), int(m.group(3))) for m in DF.finditer(text(f))]


def manifest(f):
    rows = [l.split("\t") for l in text(f).splitlines() if l.strip()]
    return len(rows), sum(int(r[1]) for r in rows) / 2 ** 30


g = lambda mib: round(mib / 1024, 2)
out = {}
d = dfs("FA-ccin2p3-67887dff.out.txt")
out["d550"] = {"listed_gib": round(sum(map(float, GIB.findall(text("FA-ccin2p3-67887dff.out.txt")))), 2),
               "df_freed_gib": g(d[0][0] - d[-1][0]), "free_before_gib": g(d[0][1]), "free_after_gib": g(d[-1][1])}
d = dfs("FA-ccin2p3-9cf1ce5d.out.txt")
out["frees"] = {"df_freed_gib": g(d[0][0] - d[-1][0]), "free_after_gib": g(d[-1][1])}
t = text("FA-ccin2p3-170b2eff.out.txt")
d = dfs("FA-ccin2p3-170b2eff.out.txt")
out["d556"] = {"listed_gib": float(GIB.findall(t)[0]), "df_freed_gib": g(d[0][0] - d[1][0]), "free_after_gib": g(d[1][1])}
n, s = manifest("preds_20261128_1901.tsv")
before, after = dfs("d605_dry_ccj_fcf9f63352a7.out")[0][1], dfs("d606_dry_ccj_cd7c21ee1fc4.out")[0][1]
out["d605"] = {"dirs": n, "gib": round(s, 2), "free_before_gib": g(before), "free_after_gib": g(after)}
n, s = manifest("preds_20261128_1934.tsv")
kept = text("d606_dry_ccj_cd7c21ee1fc4.out").count("KEPT preds")
end = dfs("d606_delete_ccj_92867486f0bd.out")[-1][1]
out["d606"] = {"dirs": n, "kept": kept, "gib": round(s, 2), "free_before_gib": g(after), "free_after_gib": g(end)}
out["total_listed_gib"] = round(out["d550"]["listed_gib"] + out["frees"]["df_freed_gib"] + out["d556"]["listed_gib"]
                                + out["d605"]["gib"] + out["d606"]["gib"], 1)
D2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cc_disk_2026-12")
DEL = re.compile(r"^deleted \w+: \d+ entries, ([0-9.]+) GiB", re.M)


def around(f):
    """(GiB deleted, free GiB before, free GiB after) of one deletion log: df lines just before and after its deletions"""
    t = open(os.path.join(D2, f), errors="replace").read()
    dels = list(DEL.finditer(t))
    pre = [m for m in DF.finditer(t) if m.start() < dels[0].start()]
    post = [m for m in DF.finditer(t) if m.start() > dels[-1].end()]
    return (round(sum(float(m.group(1)) for m in dels), 2), g(int(pre[-1].group(3))) if pre else None,
            g(int(post[0].group(3))) if post else None)


dec = {}
for k, f in (("d676", "d676_delete_ccj_3d8bd3853218.log"), ("d678_cc", "FA-ccin2p3-d3d5ab67.out.txt"),
             ("d712_cc", "FA-ccin2p3-c4590a4b.out.txt"), ("d678_lxplus", "FA-lxplus-6812c5aa.out.txt")):
    a, b, c = around(f)
    dec[k] = {"gib": a, "free_before_gib": b, "free_after_gib": c}
fams = re.findall(r"^(\S+): (\d+) directories, (\d+) files", open(os.path.join(D2, "jz_archive_sweeps_1399179_1399181.out")).read(), re.M)
q = [int(l.split()[-4]) for l in open(os.path.join(D2, "jz_quota_2026-12-06.txt")) if "/lustre/fswork" in l and not l.startswith("#")]
dec["jz_archive"] = {"families": len(fams), "dirs": sum(int(x[1]) for x in fams), "files": sum(int(x[2]) for x in fams),
                     "quota_before": q[0], "quota_after": q[1]}
dec["cc_total_gib"] = round(dec["d676"]["gib"] + dec["d678_cc"]["gib"] + dec["d712_cc"]["gib"], 2)
out["dec"] = dec
print(json.dumps(out))
