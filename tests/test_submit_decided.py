"""submit_guard's decided check (guardrails C3): a submitted job script or site run whose run.py overrides depart from
config/decided.yaml is refused unless the entry's passed design names the key."""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

CHECK = g.decided_check     # taken at import: other submit tests stub g.decided_check for the rest of the session


def script(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False)
    f.write(text)
    f.close()
    return f.name


def run(cmd, allows=lambda item, key: False):
    old = g._design_allows
    g._design_allows = allows
    try:
        return CHECK(cmd, cmdparse.commands(cmd))
    finally:
        g._design_allows = old


def test_profile_job_with_diagram_encoder_and_adamw_refused():
    # scripts/job_step_profile.sh as submitted 12-01 (1a749ade1): the diagram encoder on and AdamW, against D709, D685
    p = script(subprocess.run(["git", "-C", ROOT, "show", "1a749ade1:scripts/job_step_profile.sh"],
                              capture_output=True, text=True, check=True).stdout)
    out = run("site submit ccin2p3 FA %s --item catalog_case" % p)
    assert len(out) == 1 and "model.use_diagrams=true" in out[0] and "training.optimizer=AdamW" in out[0], out


def test_designed_departure_passes():
    p = script("python run.py model.use_diagrams=true training.iterations=500\n")
    assert run("site submit ccin2p3 FA %s --item x" % p, allows=lambda item, key: key == "model.use_diagrams") == []


def test_site_run_override_refused():
    out = run("site run --job ccin2p3 FA --item x -- python run.py ++fine_tune.target_stats=own")
    assert out and "fine_tune.target_stats=own" in out[0], out


KIT = 'DS="$1"; N="$2"; T="$3"; MODE="$4"; shift 4\nFT=()\nif [ "$MODE" = A_ft ]; then\n    FT=(fine_tune.target_stats=own)\nfi\npython run.py "${FT[@]}" x=1\n'


def test_job_kit_mode_branch():
    p = script(KIT)
    assert run("site submit ccin2p3 FA %s --item x -- kit_ds 100000 50 A" % p) == []
    out = run("site submit ccin2p3 FA %s --item x -- kit_ds 100000 50 A_ft" % p)
    assert out and "fine_tune.target_stats=own" in out[0], out


def test_decided_values_and_check_pass():
    p = script("python run.py training.optimizer=MuonAdamW data.shared_standardization=true\n")
    assert run("site submit ccin2p3 FA %s --item x" % p) == []
    bad = script("python run.py training.optimizer=AdamW\n")
    assert run("site submit ccin2p3 FA %s --item x --check" % bad) == []    # --check submits nothing


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")


def test_datasaving_parent_base_defaults_drops_case_wsd():
    # base=defaults keeps only data.eval_subsample of the finale case's FIX (job_datasaving_parent.sh): WSD never reaches run.py
    cmd = "site submit ccin2p3 FA scripts/job_datasaving_parent.sh --item x -- finale base=defaults tag=t lr=0.00133"
    assert run(cmd) == []
    assert run(cmd.replace("base=defaults ", "")) != []
