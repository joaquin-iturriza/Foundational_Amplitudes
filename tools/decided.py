#!/usr/bin/env python3
"""Joaquin's decided run settings (config/decided.yaml) checked against a run's settings (guardrails, mechanism C:
per-process standardization, AdamW, searched Muon weight decay and own fine-tune target stats all ran after he had
decided otherwise). One table, three readers: tests/test_decided_defaults.py (config/ and the sweep template),
sweep/lr_law.py require_audit (sweep configs, before submission), .claude/hooks/submit_guard.py (run.py overrides).

    python3 tools/decided.py FILE...   check sweep configs; exit 1 and the findings when any departs"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "config", "decided.yaml")
DID = re.compile(r"^D\d+$")


def table(path=TABLE):
    import yaml
    return yaml.safe_load(open(path)) or []


def same(a, b):
    """Equal as a run would read them: 'true' == True, '1.0e-8' == 1e-8, quotes ignored."""
    sa, sb = str(a).strip().strip("'\"").lower(), str(b).strip().strip("'\"").lower()
    if sa == sb:
        return True
    try:
        return float(sa) == float(sb)
    except ValueError:
        return False


def departures(flat, exempt=None, rows=None, searched=()):
    """Findings for settings `flat` ({dotted key: value}) and the searched key names, against the table; a key named in
    `exempt` ({key: D<n>}) with a decision id is allowed."""
    exempt = exempt or {}
    out = []
    for r in rows if rows is not None else table():
        k = r["key"]
        if k in exempt and DID.match(str(exempt[k])):
            continue
        if k in searched and (r.get("searched") is False or "value" in r):
            out.append("%s is searched, but %s fixes it at %s" % (k, r["decision"], r.get("value", "not " + str(r.get("not")))))
        if k not in flat:
            continue
        v = flat[k]
        if "value" in r and not same(v, r["value"]):
            out.append("%s=%s, but %s decided %s" % (k, v, r["decision"], r["value"]))
        if "not" in r and same(v, r["not"]):
            out.append("%s=%s, which %s forbids" % (k, v, r["decision"]))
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


OVR = re.compile(r"(?:^|\s)\+{0,2}([A-Za-z_][\w.]*)=('[^']*'|\"[^\"]*\"|[^\s;&|]+)")


def overrides(text):
    """The Hydra overrides key=value of the run.py calls in a command or a job script (the last one of a key wins);
    shell assignments (UPPER=...) are not overrides."""
    out = {}
    for line in text.splitlines():
        if "run.py" not in line and "run_trial.py" not in line:
            continue
        for k, v in OVR.findall(line.split("run.py", 1)[-1] if "run.py" in line else line):
            if k.isupper() or not (k.islower() or "." in k):
                continue
            out[k] = v
    return out


def main(argv):
    import yaml
    bad = 0
    for p in argv:
        for f in sweep_departures(yaml.safe_load(open(p)) or {}):
            print("%s: %s" % (p, f))
            bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
