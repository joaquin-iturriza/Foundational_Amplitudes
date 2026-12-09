"""F_g's coupling values, masses and widths for the non-SM catalogue entries, read from the UFO models MadGraph generated
them with, at each entry's parameter card (the model's defaults with the entry's param_card_patches), so F_g is defined
on them as on the SM ones (tools/target_fg.py; fg_preproc, D919 "adapt it to everything"). Suprio's note (backups/
suprio_requests/2026-12-09_fg_note.txt, section 3): one convention, half the sum over fermion helicities, values from
the generator's card. For a vertex gamma^mu (c_L P_L + c_R P_R) or (c_L P_L + c_R P_R): |g|^2 = (|c_L|^2 + |c_R|^2) / 2
(photon e^2 Q^2, Z g_Z^2 (g_V^2 + g_A^2), W (g/2)^2, Yukawa (m/v)^2); a vertex without fermions: |g|^2 = |c|^2 of its
coupling (the largest where it has several structures); a coupling's mass dimension = 4 - sum of the field dimensions
- the momenta in its Lorentz structure. Vertices with a gluon stay the module's (the event's alpha_s).

    python tools/fg_ufo_couplings.py build   CPU job on CC (site run --job): prints FGUFO <json>
    python tools/fg_ufo_couplings.py fetch   the same through site_python; writes tools/target_fg_ufo.json

The build also evaluates MadGraph's sm model at the sm card with the same rule and lists its vertices beside
target_fg.vertex_log_c2's table ("sm_check"), so the rule is checked against the convention the module already uses.
"""
import cmath
import glob
import importlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "target_fg_ufo.json")
MODELS = ("DMsimp_s_spin1", "2HDM")


class Chi:
    """the chiral content of a fermion Lorentz structure: coefficients of P_L and P_R (gamma^mu and momenta dropped)"""
    def __init__(self, l, r):
        self.l, self.r = l, r

    def __add__(self, o):
        o = o if isinstance(o, Chi) else Chi(o, o)
        return Chi(self.l + o.l, self.r + o.r)
    __radd__ = __add__

    def __neg__(self):
        return Chi(-self.l, -self.r)

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Chi) else Chi(o, o)))

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        o = o if isinstance(o, Chi) else Chi(o, o)
        return Chi(self.l * o.l, self.r * o.r)
    __rmul__ = __mul__

    def __truediv__(self, x):
        return Chi(self.l / x, self.r / x)


ONE = lambda *a: Chi(1, 1)
CHIRAL = {"Gamma": ONE, "Identity": ONE, "ProjM": lambda *a: Chi(1, 0), "ProjP": lambda *a: Chi(0, 1),
          "Gamma5": lambda *a: Chi(-1, 1), "P": ONE, "Metric": ONE, "Epsilon": ONE, "Sigma": ONE, "complex": complex}


def momenta(structure):
    """the number of momenta P(mu, i) in each term of a Lorentz structure (its degree: every term has the same), read by
    scaling all momenta by 3 (generic values per index, so P(3,1) - P(3,2) does not cancel)"""
    def gen(k):     # a generic value per function and index list, so no sum of terms cancels by accident
        return lambda *a: 1 + 0.1 * ((hash((k,) + a) % 997) / 997)

    def f(t):
        ns = {k: gen(k) for k in ("Gamma", "Identity", "Metric", "Epsilon", "Sigma", "ProjM", "ProjP", "Gamma5")}
        ns.update(complex=complex, P=lambda m, i: t * gen("P")(m, i))
        return abs(complex(eval(structure, ns)))
    return int(round(math.log(f(3.0) / f(1.0)) / math.log(3.0)))


def restriction(model_dir, mods):
    """{external parameter: value} of the model's restrict_default.dat ({} without one), matched by LHA block and code"""
    f = os.path.join(model_dir, "restrict_default.dat")
    if not os.path.exists(f):
        return {}
    by = {(p.lhablock.lower(), tuple(p.lhacode)): p.name for p in mods["parameters"].all_parameters
          if p.nature == "external"}
    out, block = {}, None
    for line in open(f):
        w = line.split("#")[0].split()
        if not w:
            continue
        if w[0].lower() == "block":
            block = w[1].lower()
        elif w[0].lower() == "decay":
            block = None
            name = by.get(("decay", (int(w[1]),)))
            if name:
                out[name] = float(w[2])
        elif block is not None:
            name = by.get((block, tuple(int(x) for x in w[:-1])))
            if name:
                out[name] = float(w[-1])
    return out


def evaluate(model_dir, patches):
    """(namespace of parameter and coupling values, the model's modules) at the card: defaults with `patches`"""
    sys.path[:0] = [model_dir, os.path.dirname(model_dir)]
    mods = {m: importlib.import_module(m) for m in ("parameters", "couplings", "vertices", "particles",
                                                     "function_library")}
    ns = {"cmath": cmath, "complex": complex, **{k: getattr(cmath, k) for k in dir(cmath) if not k.startswith("_")}}
    for f in mods["function_library"].all_functions:
        ns[f.name] = eval(f"lambda {','.join(f.arguments)}: {f.expr}", ns)
    ext = {p.name.lower(): p.name for p in mods["parameters"].all_parameters if p.nature == "external"}
    miss = [k for k in patches if k.lower() not in ext]
    assert not miss, f"{os.path.basename(model_dir)}: patches name no external parameter: {miss}"
    # MadGraph imports a model with its restrict_default.dat where it has one (the sm: CKM = 1, its masses), then the
    # entry's patches; DMsimp_s_spin1 and 2HDM have none, so their parameters.py defaults stand
    pv = restriction(model_dir, mods)
    pv.update({ext[k.lower()]: float(v) for k, v in patches.items()})
    for p in mods["parameters"].all_parameters:
        ns[p.name] = pv.get(p.name, p.value) if p.nature == "external" else eval(p.value, ns)
    for c in mods["couplings"].all_couplings:
        ns[c.name] = eval(c.value, ns)
    return ns, mods


def vertex_table(ns, mods):
    """{"a,b,c" (sorted |pdg|): [ln |g|^2, mass dimension of g]} of every vertex without a gluon or a ghost"""
    dims = {1: 1.0, 2: 1.5, 3: 1.0}
    out = {}
    for v in mods["vertices"].all_vertices:
        pdgs = sorted(abs(p.pdg_code) for p in v.particles)
        spins = [p.spin for p in v.particles]
        if 21 in pdgs or any(s not in dims for s in spins) or any(p.GhostNumber for p in v.particles):
            continue
        cs = {k: complex(ns[c.name]) for k, c in v.couplings.items()}
        if sum(s == 2 for s in spins) == 2:
            cl = cr = 0j
            for (ci, li), c in cs.items():
                ch = eval(v.lorentz[li].structure, dict(CHIRAL))
                ch = ch if isinstance(ch, Chi) else Chi(ch, ch)
                cl, cr = cl + c * ch.l, cr + c * ch.r
            g2 = (abs(cl) ** 2 + abs(cr) ** 2) / 2
        else:
            g2 = max(abs(c) ** 2 for c in cs.values())
        nmom = max(momenta(v.lorentz[li].structure) for (_, li) in cs)
        ndim = 4 - sum(dims[s] for s in spins) - nmom            # an effective vertex (two momenta): -1
        assert ndim == int(ndim), f"{v.name}: coupling of mass dimension {ndim}"
        key = ",".join(map(str, pdgs))
        lg = math.log(g2) if g2 > 0 else float("-inf")
        prev = out.get(key)
        assert prev is None or prev[1] == ndim, f"{key}: two vertices of different dimension"
        out[key] = [max(lg, prev[0]) if prev else lg, int(ndim)]
    return out


def particle_table(ns, mods):
    """{|pdg|: [mass, width]} of every particle of the model at the card"""
    out = {}
    for p in mods["particles"].all_particles:
        if p.GhostNumber or abs(p.pdg_code) in out:
            continue
        out[abs(p.pdg_code)] = [abs(complex(ns.get(p.mass.name, 0.0))), abs(complex(ns.get(p.width.name, 0.0)))]
    return out


def build():
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "tools")]   # the checkout (site_python runs a copy in $SCRATCH)
    import mg5_pipeline_final as mg
    import target_fg
    root = os.environ.get("MG5_WORK_DIR", os.path.expandvars("$WORK/mg5amcnlo"))
    cards, procs = {}, {}
    for name, e in sorted(mg.PROCESSES.items()):
        if e.get("model") not in MODELS:
            continue
        patches = dict(e.get("param_card_patches") or {})
        key = target_fg.ufo_card_key(e)
        procs[name] = key
        if key not in cards:
            cards[key] = {"model": e["model"], "patches": patches}
    res = {"processes": procs, "cards": {}}
    for key, c in cards.items():
        # a fresh interpreter state per card: the UFO modules share names across models
        for m in ("parameters", "couplings", "vertices", "particles", "function_library", "object_library", "lorentz",
                  "coupling_orders", "propagators", "decays", "write_param_card", "CT_couplings", "CT_vertices"):
            sys.modules.pop(m, None)
        ns, mods = evaluate(os.path.join(root, "models", c["model"]), c["patches"])
        res["cards"][key] = {**c, "vertices": vertex_table(ns, mods), "particles": particle_table(ns, mods)}
        sys.path[:] = [p for p in sys.path if not p.startswith(os.path.join(root, "models"))]
    for m in ("parameters", "couplings", "vertices", "particles", "function_library", "object_library", "lorentz"):
        sys.modules.pop(m, None)
    ns, mods = evaluate(os.path.join(root, "models", "sm"), {})
    sm = vertex_table(ns, mods)
    res["sm_check"] = {k: [v[0], v[1], (lambda t: None if t is None else [t[0], t[2]])(
        target_fg.vertex_log_c2([int(x) for x in k.split(",")]))] for k, v in sm.items()}
    print("FGUFO " + json.dumps(res))


def fetch():
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    script = open(os.path.abspath(__file__)).read().replace('if __name__ == "__main__":', 'if True:')
    import subprocess
    head = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h", "--", "tools/target_fg.py", "tools/fg_ufo_couplings.py", "mg5_pipeline_final.py"], capture_output=True, text=True).stdout.strip()
    # the last commit of the code read rides along so a later checkout's build is a new job, not the earlier one's result
    res = site_python(script, ["build", head], "FGUFO", job=True, timeout=600, job_timeout=900)
    res["commit"] = head
    json.dump(res, open(OUT, "w"), indent=1, sort_keys=True)
    bad = {k: v for k, v in res["sm_check"].items() if v[2] is not None and
           (abs(v[0] - v[2][0]) > 1e-6 or v[1] != v[2][1])}
    print(f"{len(res['processes'])} processes, {len(res['cards'])} cards; sm rule against the module's table: "
          f"{sum(v[2] is not None for v in res['sm_check'].values())} vertices compared, {len(bad)} differ {bad}")


if __name__ == "__main__":
    {"build": build, "fetch": fetch}.get((sys.argv[1:] or [""])[0], lambda: sys.exit(__doc__))()
