"""Move sweeps that have not started from a site whose queue has stalled to one that is running jobs.

`site pick` places a batch once, at submit time. When a site then stops starting my jobs (its fair share
dropped, a submit cap filled, others' jobs took the GPUs), its share of the batch waits there however fast
the other sites drain theirs: on 2026-10-02 rung 9's fine-tune grid sat on CC-IN2P3 at zero starts for half a
day while lxplus and Jean Zay ran everything else. This re-plans the not-yet-started part.

Two units move. A sweep none of whose trials has started and that runs DyHPO trials only moves whole: the source's
queued jobs are cancelled, its directory gets a MOVED_TO marker (sweep_manager.py then skips it), the destination
generates the sweep from the same config in git and submits it. Every other sweep with trials not yet started (one
that has started, or one of chosen points, generate_sweep --fixed-hp) moves those trials, as candidate indices of the
sweep's own pool (the same config and seed draw the same pool on every site): a chosen point keeps its index; a
pending DyHPO trial becomes the next unrun start-up candidate, then an unused candidate drawn at random, since its
surrogate's observations stay at the source (the fine-tune landscape, docs/results.tex fig:finetune_hp: guided trials
win no more often than random ones). The destination runs them with generate_sweep --extend --fixed-hp; the source's
queued trials are cancelled (on HTCondor its DAG is held, so running trials finish) and the sweep marked MOVED_TO.
Results of one sweep on two sites are merged by name (analysis/transfer/collect_sweeps.py). A fine-tune's parent
checkpoint is copied site to site (`site copy`) when the destination does not have it; recipe pools are
prebuilt there by generate_sweep's CPU job as for any new sweep.

Per site, from the sweeps matching the prefixes:
  backlog  trials not finished and not running (queued, held by a dependency, or not yet submitted)
  rate     trials finished per hour over the last --window hours (result-file times): what the site is
           actually giving me, fair share and caps included
  finish   backlog / rate (a site with no finished trial in the window is stalled, never finishing, if it has
           queued work and runs nothing; an idle site or one still running takes its rate over 48 h)
Sweeps go, one at a time, from the site that finishes last to the one that finishes first, while that
brings the later of the two finish times at least --margin hours earlier.

    python3 sweep/rebalance.py tp3_r9fte_ tp3_uu64fte_ [--apply] [--allow-jeanzay] [--window 6]
On a site (through `site run`, by the planner):
    python sweep/rebalance.py --inventory PREFIX ...      one INVENTORY JSON line
    python sweep/rebalance.py --release DEST SWEEP ...    cancel the sweeps' queued jobs, mark them MOVED_TO DEST
    python sweep/rebalance.py --release-trials DEST SWEEP ...   the same for sweeps whose pending trials move
"""
import argparse, glob, json, os, random, re, subprocess, sys, time, zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITES = ["ccin2p3", "jeanzay", "lxplus"]
LONG_WINDOW_H = 48            # hours of finished trials that set the rate of a site with none in --window
JOB_CAP = {"ccin2p3": 100}     # per-user cap on queued+running jobs (CC-IN2P3 refuses jobs past it)
STAY_H = 12                   # hours a sweep that just moved stays where it arrived (no ping-pong)
PER_SWEEP_FALLBACK = 5        # trials in a sweep whose job scripts were never written (not generated yet)


# ------------------------------------------------------------------ on a site
def _queue():
    """{sweep name: (running, queued, ids to cancel)} for my jobs in this site's scheduler."""
    import siteconf
    q = {}
    if siteconf.CLUSTER.get("scheduler") == "htcondor":
        r = subprocess.run(["condor_q", "-af", "JobBatchName", "JobStatus", "ClusterId", "JobUniverse"],
                           capture_output=True, text=True)
        if r.returncode:
            # a failed query is not an empty queue: callers would take every sweep for idle (prune.py deleting under
            # running trials, the reviewer's finding of 2026-10-09)
            raise RuntimeError("condor_q failed (%d): %s" % (r.returncode, r.stderr.strip()[-300:]))
        out = r.stdout
        for line in out.splitlines():
            p = line.split()
            if len(p) < 4:
                continue
            name = re.sub(r"_\d{4}$", "", p[0])             # DAG batch names are <sweep>_<first trial>
            run, qd, ids = q.get(name, (0, 0, []))
            if p[3] == "7":                                  # the DAG manager: removing it removes its nodes
                ids = ids + [p[2]]
            elif p[1] == "2":
                run += 1
            else:
                qd += 1
            q[name] = (run, qd, ids)
        return q
    sys.path.insert(0, os.path.join(REPO, "sweep"))
    from sweep_manager import load_registry, DEFAULT_REGISTRY
    states = {}
    by_path = {}
    r = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i %T %o"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("squeue failed (%d): %s" % (r.returncode, r.stderr.strip()[-300:]))
    out = r.stdout
    for line in out.splitlines():
        p = line.split()
        if len(p) < 2:
            continue
        states[p[0]] = p[1]
        m = re.search(r"/sweeps/([^/]+)/jobs/", p[2]) if len(p) > 2 else None
        if m:
            by_path[p[0]] = m.group(1)
    seen = set()
    for name, e in load_registry(DEFAULT_REGISTRY)["sweeps"].items():
        jobs = [j for j in e["jobs"] if j in states]
        seen.update(jobs)
        run = sum(states[j] == "RUNNING" for j in jobs)
        q[name] = (run, len(jobs) - run, [j for j in jobs if states[j] != "RUNNING"])
    # a job the registry lost (2026-10-06: tp3_eqd_r5's pretraining) is still a job of its sweep: its script's path says which
    for j, name in by_path.items():
        if j in seen:
            continue
        run, qd, ids = q.get(name, (0, 0, []))
        if states[j] == "RUNNING":
            run += 1
        else:
            qd, ids = qd + 1, ids + [j]
        q[name] = (run, qd, ids)
    return q


def _condor_nodes():
    """{sweep: (idle node job ids, DAG manager ids)} on HTCondor."""
    out = subprocess.run(["condor_q", "-af", "JobBatchName", "JobStatus", "ClusterId", "JobUniverse"],
                         capture_output=True, text=True).stdout
    d = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) < 4:
            continue
        name = re.sub(r"_\d{4}$", "", p[0])
        idle, dag = d.get(name, ([], []))
        if p[3] == "7":
            dag = dag + [p[2]]
        elif p[1] == "1":
            idle = idle + [p[2]]
        d[name] = (idle, dag)
    return d


def _pending(sd, ran):
    """(fixed candidate indices, number of DyHPO trials) among the sweep's trial scripts that have not started."""
    fixed, free = [], 0
    for f in sorted(glob.glob(os.path.join(sd, "jobs", "trial_*.sh"))):
        m = re.match(r"trial_(\d+)", os.path.basename(f))
        if not m or m.group(1) in ran:
            continue
        hp = re.search(r"--fixed-hp-idx (\d+)", open(f).read())
        if hp:
            fixed.append(int(hp.group(1)))
        else:
            free += 1
    return fixed, free


def _move_hps(sd, name, fixed, free):
    """The candidate indices the pending trials run as elsewhere: the chosen points as they are, each DyHPO trial as
    the next start-up candidate not run yet, then an unused candidate drawn at random (seeded by the sweep name)."""
    import pickle
    try:
        st = pickle.load(open(os.path.join(sd, "dyhpo_state.pkl"), "rb"))
    except Exception:
        return None
    n = len(st.get("candidates_raw", []))
    taken = {int(h) for h, _ in st.get("eval_order", [])} | set(fixed)
    taken |= {int(x[0]) if isinstance(x, tuple) else int(x) for x in st.get("in_flight", [])}
    out = list(fixed)
    for i in st.get("init_conf_indices", []):
        if len(out) - len(fixed) >= free:
            break
        if int(i) not in taken:
            out.append(int(i)); taken.add(int(i))
    rest = [i for i in range(n) if i not in taken]
    random.Random(zlib.crc32(name.encode())).shuffle(rest)
    out += rest[:free - (len(out) - len(fixed))]
    return out


def _ran(sd):
    """Trial indices of the sweep that have started on this site: both schedulers write each trial's log to
    <sweep>/output/trial_XXXX* when it starts. A result file is not enough: a trial whose result write failed (the
    EOS quota, 2026-10-03) ran all the same, and moving its sweep would run it twice."""
    return {m.group(1) for f in glob.glob(os.path.join(sd, "output", "trial_*"))
            for m in [re.match(r"trial_(\d+)", os.path.basename(f))] if m}


def inventory(prefixes, scope, window_h):
    """Backlog and rate over every sweep in `scope` (all the site's work of this kind competes for its slots);
    only sweeps matching `prefixes` may move."""
    import siteconf
    q = _queue()
    sched = siteconf.CLUSTER.get("scheduler")
    reg = {}
    if sched != "htcondor":
        sys.path.insert(0, os.path.join(REPO, "sweep"))
        from sweep_manager import load_registry, DEFAULT_REGISTRY
        reg = {n: {"scripts": [os.path.basename(i.get("script", "")) for i in e["jobs"].values()]}
               for n, e in load_registry(DEFAULT_REGISTRY)["sweeps"].items()}
    now, sweeps, recent, recent_long, hours = time.time(), {}, 0, 0, []
    # a HELD sweep is paused by hand (its jobs held in the scheduler): never moved, never counted as backlog
    names = sorted({os.path.basename(d) for p in scope for d in glob.glob(os.path.join(siteconf.SWEEP_DIR, p + "*"))
                    if not os.path.exists(os.path.join(d, "HELD"))})
    for name in names:
        sd = os.path.join(siteconf.SWEEP_DIR, name)
        res = glob.glob(os.path.join(siteconf.RESULTS_DIR, name, "results", "hp*_t*.json"))
        recent += sum(os.path.getmtime(r) > now - window_h * 3600 for r in res)
        recent_long += sum(os.path.getmtime(r) > now - LONG_WINDOW_H * 3600 for r in res)
        th = []
        for r in res:
            try:
                th.append(float(json.load(open(r))["traintime_hours"]))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        hours += th
        scripts = glob.glob(os.path.join(sd, "jobs", "trial_*.sh"))
        ran = _ran(sd)
        run, qd, ids = q.get(name, (0, 0, []))
        moved = os.path.exists(os.path.join(sd, "MOVED_TO"))
        # what will still run here: the queued trials, plus the never-submitted ones of a sweep that is being fed
        # (SLURM: scripts the registry has not seen, of a sweep it knows -- a sweep generated and never submitted
        # is a leftover, not backlog; on HTCondor the live DAG submits its own nodes). A failed trial of a
        # finished sweep is not backlog either.
        if moved:
            remaining = 0
        elif sched == "htcondor":
            remaining = max(qd, len(scripts) - len(ran)) if ids else qd
        else:
            names_ = {os.path.basename(x) for x in scripts}
            if name in reg:
                unsub = len(names_ - {os.path.basename(x) for x in reg[name]["scripts"]})
            else:                           # generated but never handed to sweep_manager: nothing will run it
                unsub = 0
            remaining = qd + unsub
        started = bool(res) or bool(ran) or run > 0
        fixed, free = _pending(sd, ran) if not moved else ([], 0)
        # a whole sweep moves only if nothing has started and it is plain DyHPO; otherwise its pending trials move
        unit = None if moved or not remaining else ("sweep" if not started and not fixed else "trials")
        hps = _move_hps(sd, name, fixed, free) if unit == "trials" else None
        if unit == "trials" and not hps:
            unit = None                     # no state to draw from: stays
        sweeps[name] = {"done": len(res), "running": run,
                        "trial_h": sorted(th)[len(th) // 2] if th else None, "queued": qd, "cancel": ids, "moved": moved,
                        "remaining": remaining, "started": started, "unit": unit, "move_hps": hps,
                        # a PINNED sweep stays where it is (priority work placed by hand, 2026-10-06: the rebalancer moved
                        # the 34 priority 32k points from lxplus, where they had been put first in line, to Jean Zay)
                        "arrived": os.path.exists(os.path.join(sd, "ARRIVED"))
                                   and now - os.path.getmtime(os.path.join(sd, "ARRIVED")) < STAY_H * 3600,
                        "movable_any": any(name.startswith(p) for p in prefixes)
                                   and not os.path.exists(os.path.join(sd, "PINNED")),
                        "movable": any(name.startswith(p) for p in prefixes)
                                   and not os.path.exists(os.path.join(sd, "PINNED"))
                                   # a sweep moved here in the last STAY_H hours stays (2026-10-06: without this the same
                                   # sweeps, first in name order, went back and forth ~90 times, losing their place each time)
                                   and not (os.path.exists(os.path.join(sd, "ARRIVED"))
                                            and now - os.path.getmtime(os.path.join(sd, "ARRIVED")) < STAY_H * 3600)}
    jobs_total = None
    if siteconf.CLUSTER.get("scheduler") != "htcondor":
        out = subprocess.run(["squeue", "-u", os.environ["USER"], "-h"], capture_output=True, text=True).stdout
        jobs_total = len(out.splitlines())
    print("INVENTORY " + json.dumps({"site": siteconf.SITE, "scheduler": siteconf.CLUSTER.get("scheduler"),
                                     "recent": recent, "window_h": window_h, "recent_long": recent_long,
                                     "running": sum(v[0] for v in q.values()), "jobs_total": jobs_total,
                                     "long_window_h": LONG_WINDOW_H,
                                     "trial_h": sorted(hours)[len(hours) // 2] if hours else None,
                                     "running_scope": sum(q.get(n, (0,))[0] for n in names), "sweeps": sweeps}))


def _not_others(ids):
    """the ids that are live registered runs of other work items (CCORCH_CANCEL_OTHER, set by `site run`): the site's
    gate refuses a cancel naming any, which would stop the whole release on every pass."""
    other = set((os.environ.get("CCORCH_CANCEL_OTHER") or "").split())
    return [i for i in ids if re.match(r"\d*", str(i)).group(0) in other]


def _held_back(name, ids):
    """True (and says so) when the sweep's jobs include registered runs of another work item: the sweep is then not
    released at all (a partial release marked MOVED_TO would run those trials on both sites)."""
    reg = _not_others(ids)
    if reg:
        print(f"KEEP {name}: job(s) {' '.join(map(str, reg))} are registered runs of another work item "
              f"(`site cancel <run> --item <item>` on the laptop moves them)")
    return bool(reg)


def release(dest, names):
    import siteconf
    q = _queue()
    for name in names:
        sd = os.path.join(siteconf.SWEEP_DIR, name)
        if (glob.glob(os.path.join(siteconf.RESULTS_DIR, name, "results", "hp*_t*.json")) or _ran(sd)
                or q.get(name, (0,))[0]):
            print(f"KEEP {name}: it has started here")
            continue
        ids = q.get(name, (0, 0, []))[2]
        if _held_back(name, ids):
            continue
        if ids:
            cmd = ["condor_rm"] if siteconf.CLUSTER.get("scheduler") == "htcondor" else ["scancel"]
            subprocess.run(cmd + ids, check=True)
        with open(os.path.join(sd, "MOVED_TO"), "w") as f:
            f.write(f"{dest} {time.strftime('%Y-%m-%d %H:%M')}\n")
        print(f"RELEASED {name} ({len(ids)} queued jobs cancelled)")


def take_back(names):
    """(on the destination) A sweep coming back whole to the site it left (_returning): clear its MOVED_TO marker and
    forget its scripts in sweep_manager's registry, so the next submit sends them again."""
    import siteconf
    sys.path.insert(0, os.path.join(REPO, "sweep"))
    from sweep_manager import load_registry, save_registry, DEFAULT_REGISTRY
    reg = load_registry(DEFAULT_REGISTRY)
    for name in names:
        mv = os.path.join(siteconf.SWEEP_DIR, name, "MOVED_TO")
        if os.path.exists(mv):
            os.remove(mv)
        reg["sweeps"].pop(name, None)
        print(f"TAKEN BACK {name}")
    save_registry(DEFAULT_REGISTRY, reg)


def release_trials(dest, names):
    """Cancel the sweeps' trials that have not started and mark the sweeps MOVED_TO: on SLURM the queued jobs, on
    HTCondor the idle node jobs, with the DAG manager held first so it submits nothing more (running trials finish)."""
    import siteconf
    condor = siteconf.CLUSTER.get("scheduler") == "htcondor"
    q = _queue()
    nodes = _condor_nodes() if condor else {}
    for name in names:
        sd = os.path.join(siteconf.SWEEP_DIR, name)
        if condor:
            idle, dag = nodes.get(name, ([], []))
            if _held_back(name, idle + dag):
                continue
            if dag:
                subprocess.run(["condor_hold"] + dag, check=True)
            if idle:
                subprocess.run(["condor_rm"] + idle, check=True)
            n = len(idle)
        else:
            ids = q.get(name, (0, 0, []))[2]
            if _held_back(name, ids):
                continue
            if ids:
                subprocess.run(["scancel"] + ids, check=True)
            n = len(ids)
        with open(os.path.join(sd, "MOVED_TO"), "w") as f:
            f.write(f"{dest} {time.strftime('%Y-%m-%d %H:%M')} (its trials not started here run there)\n")
        print(f"RELEASED {name} ({n} queued trials cancelled)")


# ------------------------------------------------------------------ on the laptop
def _has(site, path):
    """Whether `path` (relative to the checkout) exists on `site`. The answer is a line of its own: site run
    echoes the command first, so a substring test would always find the word."""
    out = site_run(site, "bash", "-c", f"test -e {path} && echo __HAVE__ || echo __MISSING__")
    return any(l.strip() == "__HAVE__" for l in out.splitlines())


def site_run(site, *cmd, timeout=900, recurring=False):
    # moving work is upkeep of every active work item: `--item *` (site refuses work outside active items and the
    # submitters on the site any sweep of a held one, ~/work/CLAUDE.md "Decisions and work items")
    # recurring: on CC-IN2P3 (its login nodes take no scripts, D544) a CPU job, each call reading the one the last started
    job = ["--recurring"] if recurring and site == "ccin2p3" else []
    p = subprocess.run(["timeout", str(timeout + 10), "site", "--timeout", str(timeout), "run", "--quote", *job, "--item", "*",
                        site, "FA", "--"] + list(cmd), capture_output=True, text=True)
    return p.stdout + p.stderr


def _earlier(new, old):
    """new < old for finish times; a stalled site (no trial finished in the window) finishes at inf, and the
    planner treats that case on its own (inf < inf is False, which kept a stalled site from ever handing off)."""
    return new < old


def _returning(site_inv, name):
    """The sweep left this SLURM site whole and ran nothing here (its MOVED_TO copy, no result, nothing queued): it
    can come back as it is, its job scripts resubmitted (2026-10-11: 21 tp3_waddm_ sweeps moved CC -> lxplus, then
    sat behind lxplus's 30 GB GPU floor, and the namesake rule kept them from going back)."""
    x = site_inv["sweeps"].get(name)
    return bool(x) and site_inv.get("scheduler") != "htcondor" and x["moved"] and not x["done"] \
        and not x["running"] and not x["queued"]


def plan(inv, margin_h, no_dest=(), exclude=()):
    """[(sweep, src, dst)] and the per-site (backlog, rate, finish) before and after."""
    st = {}
    for s, v in inv.items():
        backlog = sum(x["remaining"] for x in v["sweeps"].values())
        # a site that finished nothing in the window is stalled only if it holds queued work and runs nothing; an idle
        # site (empty queue) or one whose running trials outlast the window (32k trials) gets its rate over
        # LONG_WINDOW_H instead
        rate = v["recent"] / v["window_h"]
        if not rate and (backlog == 0 or v.get("running", 0) > 0):
            rate = v.get("recent_long", 0) / v.get("long_window_h", 1)
        # nor can a site finish its backlog faster than the trials it runs now get through it: the backlog's training
        # hours (each sweep's median trial, else the site's) over the running trials. The window's rate is history
        # (2026-10-11: lxplus kept 13/h from before a 30 GB GPU floor left it running 1 trial of 90 queued for 3 h,
        # and nothing moved)
        if backlog and v.get("trial_h") and "running_scope" in v:
            # a sweep with no result yet takes its family's median (tp3_waddm_ewc1k from the other tp3_waddm_ sweeps):
            # the site's median mixes in minute-long small-D trials
            fam = lambda n: "_".join(n.split("_")[:2])
            fam_h = {}
            for n, x in v["sweeps"].items():
                if x.get("trial_h"):
                    fam_h.setdefault(fam(n), []).append(x["trial_h"])
            th = lambda n, x: x.get("trial_h") or (sorted(fam_h[fam(n)])[len(fam_h[fam(n)]) // 2]
                                                   if fam(n) in fam_h else v["trial_h"])
            work = sum(x["remaining"] * th(n, x) for n, x in v["sweeps"].items())
            if work > 0:
                rate = min(rate, v["running_scope"] * backlog / work)
        # room left under the site's job cap: a move never plans more trials into a site than it will accept
        # (2026-10-06: moves into a full CC queue lost trials)
        cap = JOB_CAP.get(s)
        room = float("inf") if cap is None or v.get("jobs_total") is None else cap - v["jobs_total"] - 2
        st[s] = {"backlog": backlog, "rate": rate, "room": room}
    fin = lambda s, extra=0: (st[s]["backlog"] + extra) / st[s]["rate"] if st[s]["rate"] > 0 else (
        float("inf") if st[s]["backlog"] + extra > 0 else 0.0)
    before = {s: (st[s]["backlog"], st[s]["rate"], fin(s)) for s in st}
    # under `site supervise` (CCORCH_WORK set): only sweeps of an active work item move, never a held one's; a move
    # of held work was refused at the destination after its MOVED_TO marker had gone, leaving scripts that would run
    # twice once the hold is lifted (2026-10-08 review)
    import siteconf
    gated = set(siteconf.work_gate(sorted({n for v in inv.values() for n in v["sweeps"]}))[0]) \
        if os.environ.get("CCORCH_WORK") else None
    movable = {s: sorted((n for n, x in v["sweeps"].items()
                          # a site that takes no work (full filesystem) gives back what arrived there too
                          if (x["movable"] or (s in no_dest and x.get("movable_any"))) and x.get("unit")
                          # paused by hand where a HELD marker could not be written (a site that was down)
                          and not any(n.startswith(e) for e in exclude)
                          and (gated is None or n in gated)),
                         reverse=True) for s, v in inv.items()}
    moves = []
    while True:
        # the latest-finishing site that still has a sweep to give: a site whose backlog is all started sweeps
        # (CC with rung 9's half-run cells) stays as it is, and the next one is balanced instead
        for src in sorted(st, key=fin, reverse=True):
            # the first of the site's sweeps that has somewhere to go (a sweep with none is dropped and the next one
            # tried; 2026-10-06: dropping it ended the site's turn, so one namesake at the head of lxplus's list kept
            # all 335 of its movable sweeps in place while CC and Jean Zay sat idle)
            dsts = []
            while movable[src] and not dsts:
                name = movable[src][0]
                x = inv[src]["sweeps"][name]
                k = len(x["move_hps"]) if x["unit"] == "trials" else x["remaining"]
                # a whole sweep never onto a namesake; pending trials may go where the sweep also exists (a sweep
                # moved before: its results there merge by name; apply_trials clears that site's MOVED_TO marker),
                # but not onto a site where the sweep has trials running
                dsts = [s for s in st if s != src and ((name not in inv[s]["sweeps"] or _returning(inv[s], name))
                                                       if x["unit"] == "sweep"
                                                       else not inv[s]["sweeps"].get(name, {}).get("running"))]
                # a site in no_dest gives work and takes none (2026-10-07: Jean Zay's WORK inode quota, 94% full)
                dsts = [s for s in dsts if st[s]["room"] >= k and s not in no_dest]
                if not dsts:
                    movable[src].pop(0)
            if not dsts:
                continue
            dst = min(dsts, key=lambda s: fin(s, k))
            if (st[src]["rate"] == 0 and fin(dst, k) < float("inf")) \
                    or _earlier(max(fin(src, -k), fin(dst, k)), fin(src)):
                break         # a stalled source (rate 0) gains from any move to a site that will finish
        else:
            break
        movable[src].pop(0)
        st[src]["backlog"] -= k
        st[dst]["backlog"] += k
        st[dst]["room"] -= k
        moves.append((name, src, dst))
    # one sweep is a few trials: the margin is on what a site gains from all its moves together
    for src in list(st):
        was, now = before[src][2], fin(src)
        # from a stalled source every trial moved is a gain, even if what is left (started sweeps) still never finishes
        gain = float("inf") if st[src]["rate"] == 0 else was - now
        if src in {m[1] for m in moves} and not gain >= margin_h:
            for name, s_, dst in [m for m in moves if m[1] == src]:
                x = inv[src]["sweeps"][name]
                k = len(x["move_hps"]) if x["unit"] == "trials" else x["remaining"]
                st[src]["backlog"] += k; st[dst]["backlog"] -= k
            moves = [m for m in moves if m[1] != src]
    after = {s: (st[s]["backlog"], st[s]["rate"], fin(s)) for s in st}
    return moves, before, after


def _parent(name):
    """The fine-tune's parent run directory relative to the project root (runs/<exp>/<trial>), or None."""
    m = re.search(r"fine_tune\.pretrained_path:\s*\S*?/(runs/\S+)/models/",
                  open(os.path.join(REPO, "sweep", f"sweep_config_{name}.yaml")).read())
    return m.group(1) if m else None


def apply_trials(moves, inv):
    """Pending trials to the destination as chosen points, then released at the source."""
    by = {}
    for name, src, dst in moves:
        by.setdefault((src, dst), []).append(name)
    for (src, dst), names in by.items():
        for p in sorted({p for p in map(_parent, names) if p}):
            if not _has(dst, f"{p}/models"):
                holder = next((s for s in inv if s != dst and _has(s, f"{p}/models")), None)
                if holder is None or subprocess.run(["site", "copy", "--item", "*", "FA", holder, dst, p]).returncode != 0 \
                        or not _has(dst, f"{p}/models"):
                    print(f"  parent {p} not on {dst}: its trials stay on {src}")
                    names = [n for n in names if _parent(n) != p]
        lines = ['S=$(python -c "import siteconf;print(siteconf.SWEEP_DIR)")']
        for n in names:
            c = f"sweep/sweep_config_{n}.yaml"
            hps = " ".join(map(str, inv[src]["sweeps"][n]["move_hps"]))
            lines.append(f"[ -d $S/{n} ] || {{ yes n | python sweep/generate_sweep.py --config {c} --n-trials 0 >/dev/null 2>&1; }}; "
                         f"rm -f $S/{n}/MOVED_TO; touch $S/{n}/ARRIVED; python sweep/generate_sweep.py --config {c} --extend --fixed-hp {hps} "
                         f"--submit 2>&1 | grep -qiE 'submitted|submitting' && echo SUB {n} || echo FAIL {n}")
        import base64
        b = base64.b64encode("\n".join(lines).encode()).decode()
        out = site_run(dst, "bash", "-c", f"echo {b} | base64 -d > /tmp/zz_rb_$USER.sh; bash /tmp/zz_rb_$USER.sh; "
                                          f"rm -f /tmp/zz_rb_$USER.sh", timeout=3600)
        ok = re.findall(r"^SUB (\S+)", out, re.M)
        if ok:
            # "submitted" in the generator's output is not "queued": a site at its job cap refuses the jobs after it
            # (2026-10-06: two sweeps released at Jean Zay never entered CC's full queue). Release only what is in.
            out = site_run(dst, "python", "sweep/rebalance.py", "--inventory", "--scope", *ok, "--", *ok)
            line = next((l for l in out.splitlines() if l.startswith("INVENTORY ")), None)
            got = json.loads(line[len("INVENTORY "):])["sweeps"] if line else {}
            # SLURM: in the queue; HTCondor: a live DAG (its nodes are submitted by DAGMan, possibly later)
            key = "remaining" if inv[dst].get("scheduler") == "htcondor" else "queued"
            # every moved trial must be in, not some (a partial entry is a lost trial once the source is released)
            need = {n: len(inv[src]["sweeps"][n]["move_hps"]) for n in ok}
            ok = [n for n in ok if got.get(n, {}).get(key, 0) + got.get(n, {}).get("running", 0) >= need[n]]
        for n in sorted(set(names) - set(ok)):
            print(f"  {n}: its trials did not go in on {dst}: they stay on {src}")
        if ok:
            out = site_run(src, "python", "sweep/rebalance.py", "--release-trials", dst, *ok, timeout=1200)
            print(f"  {src} -> {dst}: {len(re.findall('^RELEASED', out, re.M))} sweeps' pending trials moved "
                  f"({sum(len(inv[src]['sweeps'][n]['move_hps']) for n in ok)} trials)")


def apply(moves, sites):
    """Per (source, destination): make sure the destination has every parent checkpoint, generate and submit the
    sweeps there and check each one is in its queue, and only then release them at the source. A sweep the source
    has started in the meantime (KEEP) is released again at the destination instead, so it runs once. Nothing is
    cancelled at the source before its replacement is queued, so a failure on the way leaves it where it was."""
    by = {}
    for name, src, dst in moves:
        by.setdefault((src, dst), []).append(name)
    for (src, dst), names in by.items():
        ok = []
        for p in sorted({p for p in map(_parent, names) if p}):
            if not _has(dst, f"{p}/models"):
                holder = next((s for s in sites if s != dst and _has(s, f"{p}/models")), None)
                if holder is None or subprocess.run(["site", "copy", "--item", "*", "FA", holder, dst, p]).returncode != 0 \
                        or not _has(dst, f"{p}/models"):
                    print(f"  parent {p} not on {dst}: its sweeps stay on {src}")
                    names = [n for n in names if _parent(n) != p]
        if not names:
            continue
        cfgs = [f"sweep/sweep_config_{n}.yaml" for n in names]
        if inv_sched[dst] == "htcondor":
            loop = " ".join(f"python sweep/generate_sweep.py --config {c} --submit;" for c in cfgs) + \
                " S=$(python -c 'import siteconf;print(siteconf.SWEEP_DIR)'); " + " ".join(f"touch $S/{n}/ARRIVED;" for n in names)
            site_run(dst, "bash", "-c", loop, timeout=3600)
        else:
            back = [n for n in names if _returning(inv_all[dst], n)]
            gen = " ".join(f"yes n | python sweep/generate_sweep.py --config {c} >/dev/null;"
                           for n, c in zip(names, cfgs) if n not in back) + \
                (f" python sweep/rebalance.py --take-back {' '.join(back)};" if back else "")
            dirs = " ".join(f"$(python -c 'import siteconf;print(siteconf.SWEEP_DIR)')/{n}" for n in names)
            arr = " ".join(f"touch $(python -c 'import siteconf;print(siteconf.SWEEP_DIR)')/{n}/ARRIVED;" for n in names)
            site_run(dst, "bash", "-c", f"{gen} python sweep/sweep_manager.py submit --chain --capacity 30 {dirs}; {arr}",
                     timeout=3600)
        out = site_run(dst, "python", "sweep/rebalance.py", "--inventory", "--scope", *names, "--", *names)
        line = next((l for l in out.splitlines() if l.startswith("INVENTORY ")), None)
        got = json.loads(line[len("INVENTORY "):])["sweeps"] if line else {}
        ok = [n for n in names if n in got and got[n]["queued"] + got[n]["running"] + got[n]["remaining"] > 0]
        for n in sorted(set(names) - set(ok)):
            print(f"  {n}: not queued on {dst} after generating it there: it stays on {src}")
        if not ok:
            continue
        out = site_run(src, "python", "sweep/rebalance.py", "--release", dst, *ok, timeout=1200)
        released = re.findall(r"^RELEASED (\S+)", out, re.M)
        kept = sorted(set(ok) - set(released))
        if kept:            # started at the source meanwhile: the copy just queued at the destination goes instead
            site_run(dst, "python", "sweep/rebalance.py", "--release", f"{src} (started there first)", *kept, timeout=1200)
        print(f"  {src} -> {dst}: moved {len(released)}, kept {len(kept)} (started at {src}), "
              f"{len(names) - len(ok)} failed at {dst} and stayed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="*")
    ap.add_argument("--take-back", action="store_true", help="(on a site) let the named sweeps that left it come back")
    ap.add_argument("--inventory", action="store_true", help="(on a site) print this site's INVENTORY line")
    ap.add_argument("--release", metavar="DEST", help="(on a site) cancel and mark the named sweeps as moved")
    ap.add_argument("--release-trials", metavar="DEST", help="(on a site) cancel the sweeps' pending trials, mark moved")
    ap.add_argument("--apply", action="store_true", help="carry the moves out (default: print the plan)")
    ap.add_argument("--allow-jeanzay", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="PREFIX",
                    help="sweeps never moved (paused by hand on a site where no HELD marker could be written)")
    ap.add_argument("--no-dest", nargs="*", default=[], metavar="SITE",
                    help="sites that give work but take none (a full filesystem); their ARRIVED stays do not apply")
    ap.add_argument("--scope", nargs="+", default=["tp3_"],
                    help="sweep prefixes whose backlog and finished trials set each site's load and rate")
    ap.add_argument("--window", type=float, default=6.0, help="hours of finished trials that set a site's rate")
    ap.add_argument("--margin", type=float, default=1.0, help="hours a move must bring the finish forward")
    a = ap.parse_args()
    sys.path.insert(0, REPO)
    if a.inventory:
        return inventory(a.prefixes, a.scope, a.window)
    if a.release:
        return release(a.release, a.prefixes)
    if a.release_trials:
        return release_trials(a.release_trials, a.prefixes)
    if a.take_back:
        return take_back(a.prefixes)
    sites = [s for s in SITES if a.allow_jeanzay or s != "jeanzay"]
    inv = {}
    for s in sites:
        out = site_run(s, "python", "sweep/rebalance.py", "--inventory", "--window", str(a.window),
                       "--scope", *a.scope, "--", *a.prefixes, recurring=True)
        line = next((l for l in out.splitlines() if l.startswith("INVENTORY ")), None)
        try:
            inv[s] = json.loads(line[len("INVENTORY "):]) if line else None
        except ValueError:      # cut short in transit (2026-10-11: Jean Zay's dropped packets)
            inv[s] = None
        if inv[s] is None:
            del inv[s]
            print(f"  {s}: no inventory (unreachable, not synced or cut short), left out")
    global inv_sched, inv_all
    inv_sched = {s: v["scheduler"] for s, v in inv.items()}
    inv_all = inv
    moves, before, after = plan(inv, a.margin, set(a.no_dest), tuple(a.exclude))
    for s in inv:
        b, r, f = before[s]; b2, _, f2 = after[s]
        print(f"  {s:9s} backlog {b:5d} -> {b2:5d} trials   rate {r:6.1f}/h   finish {f:6.1f} h -> {f2:6.1f} h")
    for name, src, dst in moves:
        x = inv[src]["sweeps"][name]
        what = "whole sweep" if x["unit"] == "sweep" else f"{len(x['move_hps'])} pending trials"
        print(f"  move {name}: {src} -> {dst} ({what})")
    if not moves:
        print("  nothing to move")
    elif a.apply:
        apply([m for m in moves if inv[m[1]]["sweeps"][m[0]]["unit"] == "sweep"], list(inv))
        apply_trials([m for m in moves if inv[m[1]]["sweeps"][m[0]]["unit"] == "trials"], inv)


if __name__ == "__main__":
    main()
