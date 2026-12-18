#!/usr/bin/env python3
"""Self-test for the .claude guards. Lives in a .py so the test payloads (which by design
contain the very patterns the guards match) do not themselves trip the guards when the
harness inspects the Bash command that launches this.

Run:  python3 .claude/hooks/test_guards.py
"""
import json
import os
import subprocess
import sys
import tempfile

REPO = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOOKS = os.path.join(REPO, ".claude", "hooks")

# built from pieces so this file contains no literal match either
OFF = "plot" + "ting.plot_mse_het=" + "false"
BAD_SH = f"#!/bin/bash\n#SBATCH --array=0-1\npython run.py exp_name=x {OFF} plot=true\n"
GOOD_SH = "#!/bin/bash\npython run.py exp_name=x plot=true training.lr=0.004\n"
HP_GRID = ("#!/bin/bash\n#SBATCH --array=0-5\n"
           "LRS=(1e-4 1e-3 1e-2)\nLR=${LRS[$SLURM_ARRAY_TASK_ID]}\n"
           "python run.py training.lr=${LR}\n")
ABLATION = ("#!/bin/bash\n#SBATCH --array=0-1\n"
            "LOSSES=(MSE HETEROSC)\nLOSS=${LOSSES[$SLURM_ARRAY_TASK_ID]}\n"
            "python run.py training.loss=${LOSS} training.lr=0.004\n")


def argv(hook):
    """the dispatcher runs hooks by interpreter, so a hook file need not be executable"""
    return ([sys.executable] if hook.endswith(".py") else ["bash"]) + [os.path.join(HOOKS, hook)]


def run(hook, payload):
    p = subprocess.run(argv(hook), input=json.dumps(payload),
                       capture_output=True, text=True)
    return p.returncode == 2, p.stderr


def check(desc, hook, payload, want_block):
    blocked, _ = run(hook, payload)
    ok = blocked == want_block
    print(f"  [{'PASS' if ok else 'FAIL'}] {'BLOCK' if blocked else 'allow':5s} "
          f"(want {'BLOCK' if want_block else 'allow'})  {desc}")
    return ok


def bash(cmd):
    return {"tool_name": "Bash", "tool_input": {"command": cmd}}


def write(fp, content):
    return {"tool_name": "Write", "tool_input": {"file_path": fp, "content": content}}


def agents_on_opus(d):
    """one result per agent definition: its front matter says `model: inherit`, the main session's Opus with its 1M
    window (agent redesign B8; Joaquin 2026-10-31: 300k for the agents, beyond plain opus's window), except
    mechanical-worker, which says `model: sonnet` (D213: mechanical steps on Sonnet)."""
    want_of = {"mechanical-worker.md": "sonnet"}
    out = []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not f.endswith(".md"):
            continue
        head = open(os.path.join(d, f)).read().split("---")
        front = head[1] if len(head) > 2 else ""
        want = want_of.get(f, "inherit")
        good = any(l.strip() == "model: " + want for l in front.splitlines())
        print(f"  [{'PASS' if good else 'FAIL'}] {f}: model {want if good else 'NOT ' + want}")
        out.append(good)
    return out


# a clean line of each form the project's jobs print (2026-10-30: the gridpack probes' two-word name was sorted broke)
CLEAN_SUMMARIES = ("RUN_SUMMARY lhe_probe gridpack rc=0", "RUN_SUMMARY lhe_parts rc=0")


def end_markers():
    """`site supervise` sorts a COMPLETED run clean only on an end marker of projects.toml; each clean RUN_SUMMARY
    form must match one (none may be broken by a k=v line), and a failed one (rc=1) must match none."""
    import re, tomllib
    try:
        pr = tomllib.load(open(os.path.expanduser("~/.config/ccorch/projects.toml"), "rb"))["projects"]["FA"]
    except (OSError, KeyError) as e:
        print(f"  [FAIL] projects.toml unreadable: {e}")
        return [False]
    marks = (pr.get("run_ends") or {}).get("end_markers") or []
    out = []
    for line in CLEAN_SUMMARIES:
        good = any(re.search(m, line) for m in marks)
        print(f"  [{'PASS' if good else 'FAIL'}] clean: {line}")
        out.append(good)
    bad = not any(re.search(m, "RUN_SUMMARY lhe_probe gridpack rc=1") for m in marks if "RUN_SUMMARY" in m)
    print(f"  [{'PASS' if bad else 'FAIL'}] rc=1 is no end marker")
    return out + [bad]


def run_x(cmd, payload, env):
    """a hook with arguments and a test environment: (rc, stdout, stderr); payload may be raw text."""
    p = subprocess.run(argv(cmd[0]) + cmd[1:], capture_output=True, text=True,
                       input=payload if isinstance(payload, str) else json.dumps(payload), env={**os.environ, **env})
    return p.returncode, p.stdout, p.stderr


def say(desc, good):
    print(f"  [{'PASS' if good else 'FAIL'}] {desc}")
    return good


def new_guards(d):
    """the design 2026-12 hooks through their real entry points, on a temporary transcript, log, outbox and list."""
    ok = []
    tr = os.path.join(d, "s.jsonl")
    rec = lambda r: open(tr, "a").write(json.dumps(r) + "\n")
    typed = lambda u, text: rec({"type": "user", "uuid": u, "promptId": "p" + u, "origin": {"kind": "human"},
                                 "promptSource": "typed", "timestamp": "2026-12-18T10:00:00.000Z",
                                 "message": {"role": "user", "content": text}})
    reply = lambda u, text: rec({"type": "assistant", "uuid": u, "message": {"content": [{"type": "text", "text": text}]}})
    open(tr, "w").close()
    log = os.path.join(d, "log.txt")
    env = {"WORDS_LOG": log, "OUTBOX_DIR": os.path.join(d, "outbox"), "OUTBOX_PAUSE": os.path.join(d, "pause"),
           "OUTBOX_RUNS_DB": os.path.join(d, "runs.db"), "OUTBOX_STUDIES": os.path.join(d, "S.md"),
           "OUTBOX_NOTICES": os.path.join(d, "notices.pending"),
           "OUTBOX_QUESTIONS_CMD": "printf '1. x\\n[open questions: 1, set abc123]\\n'",
           "QUESTION_CHECK_CMD": "printf '1. x\\n[open questions: 1, set abc123]\\n'",
           "QUESTION_CHECK_STATE": os.path.join(d, "qstate")}
    base = {"session_id": "sess-selftest", "transcript_path": tr}

    print("\nstudies_write_guard — a Write of an existing STUDIES.md is refused, Edit and a new file pass:")
    ok.append(check("Write of the repo's STUDIES.md", "studies_write_guard.py",
                    write(os.path.join(REPO, "STUDIES.md"), "x"), True))
    ok.append(check("Edit of STUDIES.md", "studies_write_guard.py",
                    {"tool_name": "Edit", "tool_input": {"file_path": os.path.join(REPO, "STUDIES.md")}}, False))
    ok.append(check("Write of a STUDIES.md that does not exist yet", "studies_write_guard.py",
                    write(os.path.join(d, "STUDIES.md"), "x"), False))
    ok.append(say("its own error (unreadable input) exits 0",
                  run_x(["studies_write_guard.py"], "not json", env)[0] == 0))

    print("\nwords_log — a typed message is logged, a subagent's prompt is not:")
    msg = "Rerun the fine-tunes at 8k with three seeds, selftest."
    typed("u1", msg)
    rc, _, _ = run_x(["words_log.py", "prompt"], {**base, "prompt": msg, "prompt_id": "pu1"}, env)
    got = open(log).read() if os.path.exists(log) else ""
    ok.append(say("typed message logged (rc 0)", rc == 0 and msg in got))
    rc, _, _ = run_x(["words_log.py", "prompt"], {**base, "agent_id": "a1", "prompt": "agent brief, selftest"}, env)
    ok.append(say("subagent prompt not logged", rc == 0 and "agent brief" not in open(log).read()))
    ok.append(say("its own error exits 0", run_x(["words_log.py", "prompt"], "not json", env)[0] == 0))

    print("\noutbox_hook — the empty waiting notice is blocked, a typed prompt passes, no holder refuses the turn end once:")
    waiting = ("<task-notification>\n<task-id>a0123456789abcdef</task-id>\n<status>completed</status>\n<summary>Agent \"x\" is waiting "
               "on its own background work</summary>\n<result>This agent has not reported yet: it is waiting on its own "
               "background work and will deliver its report through SubagentHandback when that finishes.\n</result>\n"
               "</task-notification>")
    rc, out, _ = run_x(["outbox_hook.py", "prompt"], {**base, "prompt": waiting}, env)
    ok.append(say("waiting notice blocked", rc == 0 and '"block"' in out))
    rc, out, _ = run_x(["outbox_hook.py", "prompt"], {**base, "prompt": msg}, env)
    ok.append(say("typed prompt passes", rc == 0 and '"block"' not in out))
    ok.append(say("turn end with no batch holder refused", run_x(["outbox_hook.py", "stop"], base, env)[0] == 2))
    ok.append(say("refused only once per turn", run_x(["outbox_hook.py", "stop"], base, env)[0] == 0))
    ok.append(say("its own error exits 0", run_x(["outbox_hook.py", "prompt"], "not json", env)[0] == 0))

    print("\nquestion_check — a question without the current list marker is refused once, with it passes:")
    reply("r1", "Joaquin, the runs ended.\nShould I rerun at 8k?")
    rc, _, _ = run_x(["question_check.py"], base, env)
    ok.append(say("question without the list refused", rc == 2))
    ok.append(say("refused only once per turn", run_x(["question_check.py"], base, env)[0] == 0))
    typed("u2", "next, selftest")
    reply("r2", "Should I rerun at 8k?\n\n1. x\n[open questions: 1, set abc123]")
    ok.append(say("question with the current marker passes", run_x(["question_check.py"], base, env)[0] == 0))
    ok.append(say("its own error exits 0", run_x(["question_check.py"], "not json", env)[0] == 0))
    return ok


def main():
    d = tempfile.mkdtemp()
    bad, good = os.path.join(d, "bad.sh"), os.path.join(d, "good.sh")
    grid, abl = os.path.join(d, "grid.sh"), os.path.join(d, "abl.sh")
    for f, c in ((bad, BAD_SH), (good, GOOD_SH), (grid, HP_GRID), (abl, ABLATION)):
        open(f, "w").write(c)

    ok = []
    print("plot_guard — must BLOCK runs configured with plotting off:")
    ok.append(check("sbatch script carrying the flag", "plot_guard.sh", bash(f"sbatch {bad}"), True))
    ok.append(check("inline run.py with the flag", "plot_guard.sh",
                    bash(f"python run.py exp_name=x {OFF}"), True))
    ok.append(check("Write a .sh carrying the flag", "plot_guard.sh",
                    write(os.path.join(d, "w.sh"), f"python run.py {OFF}\n"), True))
    print("plot_guard — must ALLOW (cleanup / clean runs must stay possible):")
    ok.append(check("sbatch a clean script", "plot_guard.sh", bash(f"sbatch {good}"), False))
    ok.append(check("grep FOR the flag (searching)", "plot_guard.sh",
                    bash(f"grep -rn {OFF} analysis/"), False))
    ok.append(check("sed REMOVING the flag (cleanup)", "plot_guard.sh",
                    bash(f"sed -i s/{OFF}//g analysis/x.sh"), False))
    ok.append(check("editing the guard's own source", "plot_guard.sh",
                    write("/x/.claude/hooks/plot_guard.sh", "plot=false"), False))
    # design 2026-12 C10: the recorded misfires, text in read-only or quoting commands
    ok.append(check("09-22 a read naming the submission", "plot_guard.sh",
                    bash(f"grep -n sbatch scripts/x.sh; echo 'sbatch {bad} {OFF}'"), False))
    ok.append(check("10-08 git show | grep sbatch", "plot_guard.sh",
                    bash(f"git show HEAD:{bad} | grep sbatch"), False))
    ok.append(check("10-26 site submit -h; grep scripts", "plot_guard.sh",
                    bash(f"site submit -h; grep pool_audit {bad}"), False))
    ok.append(check("10-29 a python heredoc quoting the flag", "plot_guard.sh",
                    bash(f"python3 - <<'E'\nprint('{OFF}')\nE"), False))
    ok.append(check("site submit of a script carrying the flag", "plot_guard.sh",
                    bash(f"site submit auto FA {bad} --item x"), True))

    print("\nhpo_guard — must BLOCK hand-rolled HP grids:")
    ok.append(check("array over training.lr", "hpo_guard.sh", bash(f"sbatch {grid}"), True))
    print("hpo_guard — must ALLOW non-HP ablations:")
    ok.append(check("array over training.loss (ablation)", "hpo_guard.sh", bash(f"sbatch {abl}"), False))
    ok.append(check("sweep_manager submit", "hpo_guard.sh",
                    bash("python sweep/sweep_manager.py submit sweeps/x"), False))


    print("\nstash -u in the shared checkout:")
    def gbash(cmd):
        return {**bash(cmd), "cwd": REPO}
    ok.append(check("git stash push -u -- a b", "git_verify_guard.py", gbash("git stash push -u -- a b"), False))
    ok.append(check("git stash -u", "git_verify_guard.py", gbash("git stash -u"), True))
    ok.append(check("git stash push -u --", "git_verify_guard.py", gbash("git stash push -u --"), True))
    ok.append(check("git stash --include-untracked", "git_verify_guard.py", gbash("git stash --include-untracked"), True))
    ok.append(check("git stash list", "git_verify_guard.py", gbash("git stash list"), False))
    ok.append(check("git stash push -- a", "git_verify_guard.py", gbash("git stash push -- a"), False))

    ok += new_guards(d)

    print("\nagents — every .claude/agents/*.md inherits the main session's opus (mechanical-worker on sonnet, D213):")
    ok += agents_on_opus(os.path.join(REPO, ".claude", "agents"))

    print("\nrun ends — FA's end markers take the RUN_SUMMARY forms its jobs print:")
    ok += end_markers()

    print(f"\n{sum(ok)}/{len(ok)} passed")
    raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
