"""submit_guard's interactive check (Joaquin 2026-12-03: "How long can it take to do a simple evaluation, use an
interactive session, how many times do I have to say this?"): an eval-only submission under 1 GPU-h without
--interactive is refused while the site's interactive partition has a free GPU."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

# FA-ccin2p3-a8581dec as sent 2026-12-03 13:12:43Z (agent a1748a0c9aeb88e64), pending in CC's batch queue after
REPLAY = ("cd /home/joaquin/work/FA && S=ltumk_shstd_scrvb_uubar_ddbar_qcdborn_nlo; REREAD=FA-ccin2p3-e36187b0 site submit "
          "ccin2p3 FA scripts/job_eval_delta_cpu.sh --allow-dirty --item loop_transfer_uudd --est-gpu-hours 0 --note "
          "\"eval_delta test: ftTL udd d5 trial_0129_r1 + scrvb udd d6/d7/d8 bests\" -- --out-dir '$SCRATCH/zz_delta' "
          "runs/ltumk_shstd_ftTL_uubar_ddbar_qcdborn_nlo_d5/trial_0129_r1 runs/${S}_d6/trial_0171 "
          "runs/${S}_d7/trial_0017 runs/${S}_d8/trial_0102 2>&1 | head -15")


def run(cmd, free):
    os.environ["SUBMIT_INTERACTIVE_FREE"] = free
    try:
        return g.interactive_check(cmd, cmdparse.commands(cmd))
    finally:
        del os.environ["SUBMIT_INTERACTIVE_FREE"]


def test_replay_refused_while_free():
    out = run(REPLAY, "ccin2p3=2")
    assert len(out) == 1 and "--interactive" in out[0] and "CPU eval" in out[0], out


def test_replay_passes_when_none_free():
    assert run(REPLAY, "ccin2p3=0") == []


def test_interactive_flag_passes():
    assert run(REPLAY.replace("--allow-dirty", "--allow-dirty --interactive"), "ccin2p3=2") == []


def test_gpu_eval_by_name_and_budget():
    c = "site submit ccin2p3 FA scripts/job_zero_shot_parent.sh --item x --est-gpu-hours %s -- runs/p"
    assert len(run(c % "0.5", "ccin2p3=1")) == 1
    assert run(c % "1.5", "ccin2p3=1") == []                       # 1 GPU-h or more: a batch job
    assert run(c % "0.5", "ccin2p3=0,jeanzay=4") == []             # the free GPU must be on the job's own site
    assert run(c.replace("ccin2p3", "jeanzay") % "0.5", "ccin2p3=3") == []


def test_whole_batch_must_fit():
    """repo-reviewer FIX: site pick offers the partition only when it holds the whole batch."""
    c = ("site submit ccin2p3 FA scripts/job_eval_delta.sh --item x --est-gpu-hours 0.2 -- runs/a; "
         "site submit ccin2p3 FA scripts/job_eval_delta.sh --item x --est-gpu-hours 0.2 -- runs/b")
    assert run(c, "ccin2p3=1") == []
    assert len(run(c, "ccin2p3=2")) >= 1


def test_training_and_cpu_run_job():
    assert run("site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x --est-gpu-hours 0.5 -- a", "ccin2p3=3") == []
    assert len(run("site run --job ccin2p3 FA -- python tools/eval_delta.py runs/x", "ccin2p3=1")) == 1
    assert run("site run --job ccin2p3 FA -- python tools/eval_delta.py runs/x", "ccin2p3=0") == []
    assert run("site run ccin2p3 FA -- squeue -u me", "ccin2p3=1") == []


def test_registered_in_problems():
    os.environ.update(SUBMIT_TEST="1", SUBMIT_ONLY="interactive", SUBMIT_INTERACTIVE_FREE="ccin2p3=1")
    try:
        assert any(p.startswith("interactive:") for p in g.problems({"tool_input": {"command": REPLAY}}))
    finally:
        for k in ("SUBMIT_TEST", "SUBMIT_ONLY", "SUBMIT_INTERACTIVE_FREE"):
            del os.environ[k]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")


def test_user_submit_cap_reached_no_refusal():
    # 2026-12-14: 4 --interactive evals accepted, the 5th hit QOSMaxSubmitJobPerUserLimit while 6 GPUs were free
    os.environ["SUBMIT_INTERACTIVE_USED"] = "4"
    try:
        assert run(REPLAY, "ccin2p3=6") == []
        os.environ["SUBMIT_INTERACTIVE_USED"] = "0"
        assert len(run(REPLAY, "ccin2p3=6")) == 1
    finally:
        del os.environ["SUBMIT_INTERACTIVE_USED"]
