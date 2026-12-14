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
    `exempt` ({key: D<n> or a reason of 10+ characters, read by the design reviewer}) is allowed."""
    exempt = exempt or {}
    out = []
    for r in rows if rows is not None else table():
        k = r["key"]
        if k in exempt and (DID.match(str(exempt[k])) or len(str(exempt[k])) >= 10):
            continue
        # unless: [{key, value, decision}]: a later decision of Joaquin's sets another target for runs carrying that
        # setting (V/B: data.target_over_born, D702/D748), so the row does not apply to them
        if any(u["key"] in flat and same(flat[u["key"]], u["value"]) for u in r.get("unless") or []):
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


def overrides(text, rows=None):
    """The Hydra overrides of the table's keys in a command or a job script (key=value, ++key=value; the last one of a
    key wins), over the whole text so arrays and continued lines count; comments and values from shell variables
    ($x) are skipped."""
    text = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    out = {}
    for r in rows if rows is not None else table():
        found = re.findall(r"(?<![\w.$/-])\+{0,2}%s=('[^']*'|\"[^\"]*\"|[^\s;&|)]+)" % re.escape(r["key"]), text)
        found = [v for v in found if not v.lstrip("'\"").startswith("$") and not set("*}{") & set(v)]   # not a ${x/a/b} pattern
        if found:
            out[r["key"]] = found[-1].strip("'\"")
    return out


PROPOSAL = re.compile(r"\b(use|using|switch\w*|chang\w*|set|make|run|fine-?tun\w*|should|whether|propos\w*|want)\b", re.I)


def _proposes(r, w, text):
    """A "not" row (never own stats) matches only where the ask proposes the forbidden value: a proposal verb in the
    clause before the phrase; "parents standardized each process with its own statistics" only describes."""
    for m in re.finditer(r"(?<![\w-])%s(?![\w])" % re.escape(w), text, re.I):
        if "not" not in r or r["key"].split(".")[-1] == w or PROPOSAL.search(re.split(r"[.;?:!]", text[:m.start()])[-1]):
            return True
    return False


def settled(text, rows=None):
    """Rows whose setting a question names (its key's identifier, muon_weight_decay, or one of its phrases, "switches to
    Muon") without naming the row's decision: a question already settled (guardrails A1). Phrases, not bare words:
    "Muon" alone was in 10 of the 75 asks since 11-25, none of them settled by D685."""
    out = []
    for r in rows if rows is not None else table():
        if re.search(r"\b%s\b" % r["decision"], text):
            continue
        last = r["key"].split(".")[-1]
        names = ([last] if "_" in last else []) + list(r.get("words") or [])
        if any(_proposes(r, w, text) for w in names):
            out.append(r)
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
