#!/usr/bin/env python3
"""Joaquin's decided run settings (config/decided.yaml) checked against a run's settings (guardrails, mechanism C:
per-process standardization, AdamW, searched Muon weight decay and own fine-tune target stats all ran after he had
decided otherwise). One table; its header names the readers.

    python3 tools/decided.py FILE...         check sweep configs; exit 1 and the findings when any departs
    python3 tools/decided.py --run FILE...   the same for runs' saved config.yaml"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "config", "decided.yaml")
DID = re.compile(r"^D\d+$")


def table(path=TABLE):
    import yaml
    return yaml.safe_load(open(path)) or []


def same(a, b):
    """Equal as a run would read them: 'true' == True, '1.0e-8' == 1e-8, null == 'null' == 'none', quotes ignored."""
    sa, sb = ("none" if s in ("null", "") else s for s in (str(x).strip().strip("'\"").lower() for x in (a, b)))
    if sa == sb:
        return True
    try:
        return float(sa) == float(sb)
    except ValueError:
        return False


def departures(flat, exempt=None, rows=None, searched=()):
    """Findings for settings `flat` ({dotted key: value}) and the searched key names, against the table; a key named in
    `exempt` ({key: D<n> or a reason of 10+ characters, read by the design reviewer}) is allowed. A row with when: {key: value} holds only for
    settings carrying it, and there an absent key is null: a config states it (a sweep built on an old run never sees the
    current default)."""
    exempt = exempt or {}
    out = []
    for r in rows if rows is not None else table():
        k = r["key"]
        if k in exempt and (DID.match(str(exempt[k])) or len(str(exempt[k])) >= 10):
            continue
        # unless: [{key, value, decision}]: a later decision of Joaquin's sets another target for runs carrying that
        # setting (V/B - U: data.target_over_born, D968), so the row does not apply to them
        if any(u["key"] in flat and same(flat[u["key"]], u["value"]) for u in r.get("unless") or []):
            continue
        if k in searched and (r.get("searched") is False or "value" in r):
            out.append("%s is searched, but %s fixes it at %s" % (k, r["decision"], r.get("value", "not " + str(r.get("not")))))
        if any(w not in searched and not same(flat.get(w), v) for w, v in (r.get("when") or {}).items()):
            continue
        if k not in flat and (k in searched or not r.get("when")):
            continue
        v = flat.get(k)
        if "value" in r and not same(v, r["value"]):
            out.append("%s=%s, but %s decided %s" % (k, v, r["decision"], r["value"]))
        if "not" in r and same(v, r["not"]):
            out.append("%s=%s, which %s forbids%s" % (k, v, r["decision"], ": state " + r["state"] if "state" in r else ""))
    return out


def sweep_departures(cfg, rows=None):
    """A sweep config: its fixed_params and searched names against the table (decided_exempt {key: D<n>} allows a
    departure), and its single fidelity against the production length it declares (production_steps)."""
    fixed = cfg.get("fixed_params") or {}
    names = {e.get("name") for e in cfg.get("search_space") or []}
    out = departures(fixed, cfg.get("decided_exempt"), rows, names)
    prod = cfg.get("production_steps")
    ts = (cfg.get("fidelity_schedule") or {}).get("t_steps") or []
    if prod is not None and [int(t) for t in ts] != [int(prod)]:
        out.append("the search runs %s steps but its production run is %s: a search runs at the production length "
                   "(HPO rule 6)" % (ts, prod))
    return out


def named(text, rows=None):
    """Rows whose setting `text` names (one of the row's words, a regex; or its key's identifier, muon_weight_decay)
    without naming the row's decision: words about something Joaquin has settled."""
    out = []
    for r in rows if rows is not None else table():
        last = r["key"].split(".")[-1]
        words = ([re.escape(last)] if "_" in last else []) + list(r.get("words") or [])
        if not re.search(r"\b%s\b" % r["decision"], text) and any(
                re.search(r"(?<![\w-])(?:%s)(?!\w)" % w, text, re.I) for w in words):
            out.append(r)
    return out


STATUS = re.compile(r"^- status:\s*(\w+)", re.M)


def reopened(old, new, rows=None):
    """Rows a STUDIES.md section names without their decision, when its change old -> new sets a done or held study
    running (finetune_mechanism 2026-12-18, on the momentum rescale that D561 had settled under another study)."""
    was, now = (STATUS.search(x or "") for x in (old, new))
    return named(new, rows) if was and now and was[1] in ("done", "held") and now[1] == "running" else []


def flatten(x, p=""):
    out = {}
    for k, v in (x or {}).items():
        out.update(flatten(v, p + str(k) + ".") if isinstance(v, dict) else {p + str(k): v})
    return out


def run_departures(cfg, rows=None):
    """A run's saved config.yaml against the table. The model row is left out: a saved config holds the network's block,
    not the group's name."""
    return departures(flatten(cfg), rows=[r for r in (rows if rows is not None else table()) if r["key"] != "model"])


def main(argv):
    import yaml
    run = argv[:1] == ["--run"]
    bad = 0
    for p in argv[run:]:
        cfg = yaml.safe_load(open(p)) or {}
        for f in run_departures(cfg) if run else sweep_departures(cfg):
            print("%s: %s" % (p, f))
            bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
