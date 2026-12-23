#!/usr/bin/env python3
"""The batch holder (design C5): a background task of the main session that runs all the time.

    python3 tools/batch_timer.py [--session S]        run it with Bash run_in_background; restart it after each `take`

It writes its pid file (.claude/outbox/batch_timer.FA.<session>.pid: pid and start ticks) and exits only when the
oldest held report that is not routine is 10 minutes old, or when Joaquin's pause is lifted with such a report held.
Held ROUTINE reports never make it exit; `take` marks them sent with no message. Its exit is the harness's
notice that wakes the session; the last line it prints says what to do. While a holder runs and its launch has no
notice in the transcript, the outbox hook holds reports instead of starting a turn for each.

Broken holder: at start, 3 earlier holders of this session that ended within 60 s of their start, inside the last 15
minutes, write .claude/outbox/<session>.broken (reports then go through unheld, the turn-end check passes, Joaquin's
next message says so once) and this one exits with DO NOT RESTART. A holder alive for 10 minutes removes the file.
A second holder for a session whose holder is alive exits at once with DO NOT RESTART.
It also exits, every BATCH_NEEDS_S (600 s) while Joaquin's pause is off, when tools/needs_worker.py --new lists a key
`take` has not shown (a running study with no live worker and work it can do, a step on the main session's call, a
hold with no words of his): with no reports at all the main session still wakes for it (agent_redesign step 51).
BATCH_POLL overrides the poll interval, BATCH_NEEDS_S and BATCH_NEEDS_CMD the needs check (tests)."""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import outbox  # noqa: E402

POLL = float(os.environ.get("BATCH_POLL", "5"))
QUICK_S, BROKEN_WINDOW_S, BROKEN_N, HEAL_S = 60, 900, 3, 600


def runs_path(session):
    return outbox.path(session, "holder.jsonl")


def beat_path(session, pid):
    return outbox.path(session, "holder.%d.beat" % pid)


def runs(session):
    return outbox.read_jsonl(runs_path(session))


def record(session, rec):
    with open(runs_path(session), "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def quick_exits(session, t):
    """earlier holders that ended within 60 s of their start inside the last 15 minutes; a holder killed without
    writing its end ends at its last heartbeat."""
    starts = {r["pid"]: r for r in runs(session) if "start" in r}
    ends = {r["pid"]: r for r in runs(session) if "end" in r}
    n = 0
    for pid, s in starts.items():
        if t - s["start"] > BROKEN_WINDOW_S:
            continue
        e = ends.get(pid)
        if e and e.get("reason") == "duplicate":
            continue
        if e:
            end = e["end"]
        elif outbox.proc_ticks(pid) == s.get("ticks"):
            continue                                  # still alive
        else:
            try:
                end = os.path.getmtime(beat_path(session, pid))
            except OSError:
                end = s["start"]
        if end - s["start"] < QUICK_S:
            n += 1
    return n


_routine_seen = {}          # report id -> (time checked, why it is not routine or None)


def oldest_held(session, transcript):
    """the time of the oldest held report that is not routine, or None. A ROUTINE report never makes the window
    (nothing would be sent, and a turn must print text), nor does a reviewer's whose worker has ended (it is for the next
    worker), unless outbox.wakes() says why it does; that
    reading is redone at most once a minute."""
    held = []
    for e in outbox.load(session):
        if e["state"] != "held" or (not e.get("study") and outbox.launched_by_agent(transcript, e["agent"])):
            continue
        if e["routine"]:
            t, why = _routine_seen.get(e["id"], (0, None))
            if time.time() - t > 60:
                why = outbox.wakes(session, e, transcript)
                _routine_seen[e["id"]] = (time.time(), why)
            if not why:
                continue
        held.append(e["time"])
    return min(held) if held else None


NEEDS_S = float(os.environ.get("BATCH_NEEDS_S", "600"))   # how often tools/needs_worker.py --new is asked
NEEDS_CMD = os.environ.get("BATCH_NEEDS_CMD") or "python3 %s --new" % os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "needs_worker.py")


ONCE_S = float(os.environ.get("BATCH_ONCE_S", str(QUICK_S)))   # how often a held report with an at-once line is looked at again;
#                           never under QUICK_S: a holder that ends sooner counts as a crash, and three switch the batch off


def needs_new():
    """True when tools/needs_worker.py lists a key take has not shown (exit 3); a failure is no wake (take prints it)."""
    import subprocess
    try:
        return subprocess.run(NEEDS_CMD, shell=True, capture_output=True, timeout=300).returncode == 3
    except Exception:      # noqa: BLE001
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=os.environ.get("CLAUDE_CODE_SESSION_ID") or "?")
    ap.add_argument("--transcript", help="the session's transcript (default: found from the session id)")
    a = ap.parse_args(argv)
    s, tr = a.session, a.transcript or outbox.transcript_of(a.session)
    os.makedirs(outbox.DIR, exist_ok=True)
    pid, t0 = os.getpid(), time.time()
    ticks = outbox.proc_ticks(pid)
    if outbox.pid_ok(s):
        other = open(outbox.pid_path(s)).read().split()[0]
        record(s, {"pid": pid, "start": t0, "ticks": ticks})
        record(s, {"pid": pid, "end": time.time(), "reason": "duplicate"})
        print("HOLDER: DO NOT RESTART: holder pid %s already runs for session %s" % (other, s))
        return 0
    n = quick_exits(s, t0)
    record(s, {"pid": pid, "start": t0, "ticks": ticks})
    if n >= BROKEN_N:
        if not outbox.broken(s):
            outbox.write_json(outbox.path(s, "broken"), {"time": t0, "told": False,
                              "why": "%d holder exits within 60 s of their start inside 15 minutes" % n})
        record(s, {"pid": pid, "end": time.time(), "reason": "broken"})
        print("HOLDER: DO NOT RESTART: the holder is broken (%d exits within 60 s of their start inside 15 minutes); "
              "reports go through unheld. Start it again only after 15 minutes." % n)
        return 0
    with open(outbox.pid_path(s), "w") as f:
        f.write("%d %s\n" % (pid, ticks))
    reason, was_paused, last_nw, last_once = "error", False, t0, t0
    try:
        while True:
            t = time.time()
            open(beat_path(s, pid), "w").close()
            if t - t0 > HEAL_S and outbox.broken(s):
                os.unlink(outbox.path(s, "broken"))
            old = oldest_held(s, tr)
            if not outbox.paused() and t - last_nw >= NEEDS_S:
                last_nw = t
                if needs_new():
                    reason = "studies need a worker"
                    break
            if not outbox.paused() and t - last_once >= ONCE_S:
                last_once = t
                if outbox.due_at_once(s, tr):
                    reason = "he asked for it at once and its checks have closed"
                    break
            if outbox.paused():
                was_paused = True
            elif was_paused and old is not None:
                reason = "pause lifted"
                break
            else:
                was_paused = False
                if old is not None and t - old >= outbox.WINDOW_S:
                    reason = "window"
                    break
            time.sleep(POLL)
    finally:
        record(s, {"pid": pid, "end": time.time(), "reason": reason})
        try:
            if open(outbox.pid_path(s)).read().split()[0] == str(pid):
                os.unlink(outbox.pid_path(s))
            os.unlink(beat_path(s, pid))
        except (OSError, IndexError):
            pass
    n = len([e for e in outbox.load(s) if e["state"] == "held"])
    print("HOLDER: %s, %d report(s) held. Send the batch: `python3 tools/outbox.py take`, then restart this holder "
          "(Bash run_in_background `python3 tools/batch_timer.py`) in the same turn." % (reason, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
