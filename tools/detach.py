#!/usr/bin/env python3
"""Run a command fully detached from the calling agent (it survives the session); when it exits, write a done-file.

  tools/detach.py [--entry <study>] [--name <label>] [--sweep <sweeps_local/name> ...] -- <command...>
  tools/detach.py [--entry <study>] --name <label> [--sweep ...] --each "<cmd 1>" --each "<cmd 2>" ...

For long-lived local processes such as sweep drivers (design C3, 2026-12-18). The end is no `site event` any more: the
done-file `<log>.done`, and `<dir>/detach.done` for each --sweep dir, is a JSON line {"rc", "label", "log", "pid",
"entry", "ended"}, written atomically when the command ends; `site wait --sweep <dir>` reads it (rc 0: the driver
ended; rc != 0: its own exit). A done-file left in a --sweep dir by an earlier driver is moved to detach.done.prev
when the new one starts, and the dir's detach.owner takes the new job's token; a job whose token is no longer the
dir's owner does not write its done-file there, so an old driver ending late never reads as the new one's end.

--each: N shell commands started in parallel as one detached job; one done-file when all have ended, rc = the
largest, and the main log lists each command's rc; command i's output in <log>.<i>.

Prints the log path and the PID at once. Log: ~/.local/share/ccorch/detached/<timestamp>_<label>.log."""
import argparse, os, re, subprocess, time

D = os.path.expanduser("~/.local/share/ccorch/detached")

# writes $log.done and every --sweep dir's detach.done (paths after "--done", up to "--"), each through a .tmp + mv
DONE = r'''
done_files() {  # rc
  local js f
  js=$(printf '{"rc": %d, "label": "%s", "log": "%s", "pid": %d, "entry": "%s", "ended": %d}' \
       "$1" "$label" "$log" "$$" "$entry" "$(date +%s)")
  for f in "$log.done" "${dones[@]}"; do
    # a sweep dir's done-file only while the dir is still this job's (detach.owner holds its token): a newer driver took it over
    [ "$f" = "$log.done" ] || [ ! -e "$(dirname "$f")/detach.owner" ] || [ "$(cat "$(dirname "$f")/detach.owner" 2>/dev/null)" = "$token" ] || continue
    printf '%s\n' "$js" > "$f.tmp" && mv -f "$f.tmp" "$f"; done
}
'''

WRAP = r'''
log="$1"; label="$2"; entry="$3"; token="$4"; shift 4
dones=(); while [ "$1" != "--" ]; do dones+=("$1"); shift; done; shift
''' + DONE + r'''
"$@" </dev/null >>"$log" 2>&1
rc=$?
echo "[detach] $label exited rc=$rc; last line: $(grep -v '^[[:space:]]*$' "$log" | tail -n 1 | cut -c1-200)" >>"$log"
done_files "$rc"
'''

WRAP_EACH = r'''
log="$1"; label="$2"; entry="$3"; token="$4"; shift 4
dones=(); while [ "$1" != "--" ]; do dones+=("$1"); shift; done; shift
''' + DONE + r'''
i=0; pids=()
for c in "$@"; do i=$((i+1)); echo "[$i] $c" >>"$log"; bash -c "$c" </dev/null >"$log.$i" 2>&1 & pids+=($!); done
rcs=(); max=0; i=0
for p in "${pids[@]}"; do i=$((i+1)); wait "$p"; r=$?; rcs+=("$i:rc=$r"); [ "$r" -gt "$max" ] && max=$r
  echo "[$i] rc=$r; last line: $(grep -v '^[[:space:]]*$' "$log.$i" | tail -n 1 | cut -c1-160)" >>"$log"; done
echo "[detach] $label: $i commands ended, rc=$max (${rcs[*]})" >>"$log"
done_files "$max"
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", default="", help="the study the command belongs to (recorded in the done-file)")
    ap.add_argument("--name")
    ap.add_argument("--sweep", action="append", default=[], help="a sweeps_local/<name> dir the command drives (repeat)")
    ap.add_argument("--each", action="append", default=[], help="a shell command of a parallel batch (repeat)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if a.each and cmd:
        ap.error("--each or a command after --, not both")
    if not cmd and not a.each:
        ap.error("no command")
    if a.each and not a.name:
        ap.error("--each needs --name")
    label = re.sub(r"[^A-Za-z0-9_.-]", "_", a.name or os.path.basename(cmd[0]))
    dones = []
    token = "%d-%s" % (os.getpid(), time.time())
    for d in a.sweep:   # all of them before anything is moved or written in any
        if not os.path.isdir(d):
            ap.error("--sweep %s: no such directory" % d)
    for d in a.sweep:
        f = os.path.join(os.path.abspath(d), "detach.done")
        if os.path.exists(f):
            os.replace(f, f + ".prev")
        open(os.path.join(os.path.dirname(f), "detach.owner"), "w").write(token)
        dones.append(f)
    os.makedirs(D, exist_ok=True)
    log = os.path.join(D, "%s_%s.log" % (time.strftime("%Y%m%d-%H%M%S"), label))
    entry = re.sub(r'["\\]', "_", a.entry)
    p = subprocess.Popen(["bash", "-c", WRAP_EACH if a.each else WRAP, "detach", log, label, entry, token] + dones + ["--"]
                         + (a.each or cmd), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, cwd=os.getcwd())
    for f in dones:     # where the wait finds the driver's log to tell a quiet driver from a stalled one
        open(os.path.join(os.path.dirname(f), "detach.log"), "w").write("%s\n%d\n" % (log, p.pid))
    print("log %s\npid %d" % (log, p.pid))
    for f in dones:
        print("done-file %s" % f)


main()
