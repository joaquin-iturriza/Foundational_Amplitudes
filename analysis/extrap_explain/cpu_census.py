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
        "config_path": re.compile(r"--config-path\s+(\S+)"), "parent": re.compile(r"EXTRAP_PARENT=(\S+)")}
out = []
roots = sys.argv[1:]
files = []
for r in roots:
    for depth in ("*", "*/*", "*/*/*"):
        files += [f for f in glob.glob(os.path.join(r, depth)) if f.endswith((".out", ".log", ".err"))
                  and "/.venv/" not in f and os.path.isfile(f)]
for f in sorted(set(files)):
    rec = {"file": os.path.basename(f), "diag": False, "basis": []}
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
ROOTS = {"ccin2p3": ["."], "lxplus": ["$SUBMIT_DIR/logs", "."]}


def fetch(site):
    b64 = base64.b64encode(SCAN_SRC.encode()).decode()
    f = "$SCRATCH/zz_probe_cpu_census_$$.py"
    cmd = f"echo {b64} | base64 -d > {f} && python {f} {' '.join(ROOTS[site])}; rm -f {f}"
    job = ["--job", "--timeout", "3000"] if site == "ccin2p3" else []
    r = subprocess.run(["site", "--timeout", "3000", "run", *job, site, "FA", "--", cmd], capture_output=True,
                       text=True, timeout=3200)
    line = next((l for l in r.stdout.splitlines() if l.startswith("SCAN ")), None)
    if line is None:
        sys.exit(f"cpu_census: no SCAN line from {site} (rc {r.returncode}): " + (r.stdout + r.stderr)[-600:])
    recs = json.loads(gzip.decompress(base64.b64decode(line.split(" ", 1)[1])))
    os.makedirs(DATA, exist_ok=True)
    with gzip.open(os.path.join(DATA, f"cpu_census_{site}.json.gz"), "wt") as fh:
        json.dump(recs, fh)
    print(f"cpu_census: {site}: {len(recs)} logs, {sum(r['diag'] for r in recs)} with the llm4lhc encoder")


def family(node):
    """kernel family of a node (census finding 2026-12-02): A measured (CC V100 4214R, htc 0143 EPYC 9335), B measured
    (htc 0025 EPYC 7302) or inferred (htc 0026-0063), else unmeasured"""
    if not node:
        return "unknown"
    m = re.match(r"ccwgslurm0(\d+)", node)
    if m and 100 <= int(m.group(1)) <= 115:
        return "A"
    m = re.match(r"ccwslurm0*(\d+)", node)
    if m:
        n = int(m.group(1))
        return "A" if n == 143 else "B" if n == 25 else "B?" if 26 <= n <= 63 else f"htc{n:04d}"
    return node.split(".")[0]


def classify():
    import sqlite3
    reg = sqlite3.connect(os.path.expanduser("~/.local/share/ccorch/runs.db"))
    items = dict(reg.execute("SELECT id, item FROM runs WHERE project='FA'").fetchall())
    recs = []
    for site in ROOTS:
        p = os.path.join(DATA, f"cpu_census_{site}.json.gz")
        if os.path.exists(p):
            recs += [dict(r, site=site) for r in json.load(gzip.open(p, "rt"))]
    node = lambda r: (r.get("host") or r.get("nodelist") or r.get("remote") or [None])[0]
    rd = lambda s: s.rstrip("/").split("/runs/", 1)[-1] if s else s
    # the node that trained each run dir: a log whose run_dir is that dir and that has no parent it reads from
    trained = {}
    for r in recs:
        for d in r.get("run_dir", []):
            trained.setdefault(rd(d), node(r))
    flagged, n_diag = [], 0
    for r in recs:
        if not r["diag"]:
            continue
        n_diag += 1
        pars = [rd(re.sub(r"/(models|sigma_stage).*$", "", p)) for k in ("pretrained", "config_path", "parent")
                for p in r.get(k, [])]
        pars = [p for p in pars if p and p not in {rd(d) for d in r.get("run_dir", [])}]
        fr = family(node(r))
        for p in pars:
            fp = family(trained.get(p))
            if fp != fr and not r["basis"]:
                run = (r.get("run") or [None])[0]
                flagged.append({"run": run, "item": items.get(run), "site": r["site"], "node": node(r), "family": fr,
                                "parent": p, "parent_node": trained.get(p), "parent_family": fp})
    by_item = {}
    for f in flagged:
        by_item.setdefault(f["item"] or "unregistered", set()).add(f["parent"])
    out = {"n_logs": len(recs), "n_diag": n_diag, "n_flagged": len(flagged),
           "by_item": {k: sorted(v) for k, v in sorted(by_item.items())}, "flagged": flagged}
    json.dump(out, open(os.path.join(DATA, "cpu_census.json"), "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    fetch(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "fetch" else classify()
