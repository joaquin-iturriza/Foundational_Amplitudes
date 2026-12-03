"""extrap_explain step 9: which diagram-input runs were read or fine-tuned on another CPU kernel family than the one
their network trained on (the llm4lhc diagram encoder takes its Laplacian PEs from the node's LAPACK; census finding
2026-12-02). Replaces the per-run `site logs` census (2309 CC logs read, 3342 not; lxplus logs unreachable that way).
    python analysis/extrap_explain/cpu_census.py fetch <site>   # one scan of every job log on the site
                                                               # (CC: a CPU job; call again to read it)
    python analysis/extrap_explain/cpu_census.py               # classify both sites' scans; last line: the JSON
Scan: per job log, the lines a run prints about where and what it ran: the node (site's `host=` line, Slurm's Nodelist,
condor's RemoteHost), its run id and run_dir, whether the llm4lhc diagram encoder was built, its parents (fine-tune
pretrained_path, --config-path, EXTRAP_PARENT) and any lap_pe_basis line (a read served from the training basis).
"""
import base64, gzip, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

SCAN_SRC = r'''
import base64, glob, gzip, json, os, re, sys
pats = {"host": re.compile(r"\bhost=(\S+)"), "run": re.compile(r"\brun=(FA-[a-z]+-[0-9a-f]+)"),
        "nodelist": re.compile(r"Nodelist:\s+(\S+)"), "remote": re.compile(r"RemoteHost\S*\s*=?\s*\S*@?(\S+)"),
        "run_dir": re.compile(r"\brun_dir=(\S+)"), "pretrained": re.compile(r"pretrained_path=(\S+)"),
        "config_path": re.compile(r"--config-path\s+(\S+)"), "parent": re.compile(r"EXTRAP_PARENT=(\S+)"),
        "gpu_total": re.compile(r"GPU RAM information: .*max_total = (\S+ GB)")}
out = []
roots = sys.argv[1:]
files = []
for r in roots:
    for depth in ("*", "*/*", "*/*/*"):
        files += [f for f in glob.glob(os.path.join(r, depth)) if f.endswith((".out", ".log", ".err"))
                  and "/.venv/" not in f and os.path.isfile(f)]
for f in sorted(set(files)):
    rec = {"file": os.path.basename(f), "path": f, "diag": False, "basis": []}
    try:
        with open(f, errors="replace") as fh:
            for i, line in enumerate(fh):
                if i > 20000:
                    break
                if "Diagram conditioning (llm4lhc" in line or "Diagram encoder (llm4lhc" in line:
                    rec["diag"] = True
                if "lap_pe_basis" in line and len(rec["basis"]) < 3:
                    rec["basis"].append(line.strip()[:200])
                for k, p in pats.items():
                    m = p.search(line)
                    if m:
                        rec.setdefault(k, [])
                        if m.group(1) not in rec[k] and len(rec[k]) < 4:
                            rec[k].append(m.group(1)[:300])
    except OSError:
        continue
    if len(rec) > 3 or rec["diag"]:
        out.append(rec)
print("SCAN " + base64.b64encode(gzip.compress(json.dumps(out).encode())).decode())
'''

# site -> (log roots relative to the checkout, how the scan runs)
ROOTS = {"ccin2p3": ["."], "lxplus": ["$SUBMIT_DIR/logs", "."], "jeanzay": ["."]}


def fetch(site, roots=None, name=None):
    """roots: directories to scan instead of the site's job-log roots (the parents' run dirs, whose out_N.log name
    the GPU through its memory: 34.1 GB a V100 node, family A); name: the output's suffix"""
    b64 = base64.b64encode(SCAN_SRC.encode()).decode()
    f = "$SCRATCH/zz_probe_cpu_census_$$.py"
    cmd = f"echo {b64} | base64 -d > {f} && python {f} {' '.join(roots or ROOTS[site])}; rm -f {f}"
    job = ["--job", "--timeout", "3000"]   # a scan of thousands of logs is CPU work, never a login node's (D544)
    r = subprocess.run(["site", "--timeout", "3000", "run", *job, site, "FA", "--", cmd], capture_output=True,
                       text=True, timeout=3200)
    line = next((l for l in r.stdout.splitlines() if l.startswith("SCAN ")), None)
    if line is None:
        sys.exit(f"cpu_census: no SCAN line from {site} (rc {r.returncode}): " + (r.stdout + r.stderr)[-600:])
    recs = json.loads(gzip.decompress(base64.b64decode(line.split(" ", 1)[1])))
    os.makedirs(DATA, exist_ok=True)
    with gzip.open(os.path.join(DATA, f"cpu_census_{name or site}.json.gz"), "wt") as fh:
        json.dump(recs, fh)
    print(f"cpu_census: {site}: {len(recs)} logs, {sum(r['diag'] for r in recs)} with the llm4lhc encoder")


def family(node):
    """kernel family of a node (census finding 2026-12-02): "A" measured (CC V100 4214R, htc 0143 EPYC 9335), "B"
    measured (htc 0025 EPYC 7302) or inferred from the 12-01 bisect (htc 0026-0063), "unmeasured" for every other
    node (other htc, CC H100, lxplus, Jean Zay) and "unknown" when no node was found"""
    if node == "A":   # a parent placed by its GPU's memory (classify)
        return "A"
    if not node:
        return "unknown"
    m = re.match(r"ccwgi?slurm0(\d+)", node)
    if m and 100 <= int(m.group(1)) <= 115:
        return "A"
    m = re.match(r"ccwslurm0*(\d+)", node)
    if m:
        n = int(m.group(1))
        return "A" if n == 143 else "B" if 25 <= n <= 63 else "unmeasured"
    return "unmeasured"


def jobid(f):
    """the scheduler id in a log's name: Slurm <name>_<id>.out|err, condor <name>.<cluster>.<proc>.out|err|log"""
    m = re.search(r"(\d{6,})(?:\.\d+)?\.(?:out|err|log)$", f)
    return m.group(1) if m else None


def classify():
    """a run (one scheduler job: its .out holds the node and arguments, its .err the encoder lines) is flagged when it
    built the llm4lhc encoder, loads a parent's weights (pretrained_path, EXTRAP_PARENT) and runs in another kernel
    family than the job that trained that parent; a parent whose training log is gone or names no node is 'unknown'
    and listed apart. Hydra's out_N.log carry no node and are skipped."""
    import sqlite3
    reg = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    ids = {(site, str(sid).split(".")[0]): (rid, item) for rid, site, sid, item in
           reg.execute("SELECT id, site, sched_id, item FROM runs WHERE project='FA'")}
    jobs = {}
    for site in ROOTS:
        p = os.path.join(DATA, f"cpu_census_{site}.json.gz")
        if not os.path.exists(p):
            continue
        for r in json.load(gzip.open(p, "rt")):
            j = jobid(r["file"])
            if j is None:
                continue
            a = jobs.setdefault((site, j), {"site": site, "job": j, "diag": False, "basis": []})
            a["diag"] |= r["diag"]; a["basis"] += r["basis"]
            for k, v in r.items():
                if isinstance(v, list) and k != "basis":
                    a.setdefault(k, []).extend(x for x in v if x not in a.get(k, []))
    node = lambda r: (r.get("host") or r.get("nodelist") or r.get("remote") or [None])[0]
    rd = lambda s: re.sub(r"/(models|sigma_stage)(/.*)?$", "", s.rstrip("/")).split("/runs/", 1)[-1]
    trained = {}   # run dir -> node of the first job that wrote it without loading a parent
    for r in jobs.values():
        par = [x for x in r.get("pretrained", []) + r.get("parent", []) if x not in ("null", "None", "")]
        for d in r.get("run_dir", []):
            if not par:
                trained.setdefault(rd(d), node(r))
    # parents with no node in any job log: their own out_N.log name the GPU by its memory (`parents` scan)
    pp = os.path.join(DATA, "cpu_census_parents_ccin2p3.json.gz")
    gpu_family = {"34.1 GB": "A", "1e+02 GB": "H100"}   # V100 node: 4214R, family A; CC H100 nodes
    if os.path.exists(pp):
        for r in json.load(gzip.open(pp, "rt")):
            d = rd(os.path.dirname(r["path"]).replace("runs/", "/runs/", 1))
            fam = gpu_family.get((r.get("gpu_total") or [None])[0])
            if fam and d not in trained:
                trained[d] = fam
    flagged, unknown, unmeasured, n_diag = [], {}, [], 0
    for (site, j), r in jobs.items():
        if not r["diag"]:
            continue
        n_diag += 1
        own = {rd(d) for d in r.get("run_dir", [])}
        pars = {rd(x) for x in r.get("pretrained", []) + r.get("parent", []) if x not in ("null", "None", "")} - own
        rid, item = ids.get((site, j), (None, None))
        fr = family(node(r))
        for p in sorted(pars):
            fp = family(trained.get(p))
            rec = {"run": rid, "item": item, "site": site, "job": j, "node": node(r), "family": fr, "parent": p,
                   "parent_node": trained.get(p), "parent_family": fp}
            if r["basis"]:
                continue   # read with the training basis
            if "unknown" in (fp, fr):
                unknown.setdefault(p, []).append(rec)
            elif "unmeasured" in (fp, fr):
                unmeasured.append(rec)   # its CPU kind was never measured: listed apart, never flagged
            elif fp != fr:
                flagged.append(rec)
    def by_item(recs):
        b = {}
        for f in recs:
            b.setdefault(f["item"] or "unregistered", set()).add(f["parent"])
        return {k: sorted(v) for k, v in sorted(b.items())}
    out = {"sites_scanned": sorted({k[0] for k in jobs}), "n_jobs": len(jobs), "n_diag": n_diag,
           "n_flagged": len(flagged), "by_item": by_item(flagged),
           "n_unmeasured": len(unmeasured), "unmeasured_by_item": by_item(unmeasured),
           "unknown_parents": {p: len(v) for p, v in sorted(unknown.items())}, "flagged": flagged}
    json.dump(out, open(os.path.join(DATA, "cpu_census.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "fetch":
        fetch(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "parents":   # the unknown parents' own logs, on CC
        d = json.load(open(os.path.join(DATA, "cpu_census.json")))["unknown_parents"]
        fetch(sys.argv[2], [f"runs/{p}" for p in d], f"parents_{sys.argv[2]}")
    else:
        classify()
