# sourced by the loop_r submitters: reg <note> prints the sched_id of the newest run of that note not FAILED/CANCELLED
reg() { python3 -c "import sqlite3,sys; r=sqlite3.connect('$HOME/.local/share/ccorch/runs.db').execute(\"select sched_id from runs where note=? and state not in ('FAILED','CANCELLED') order by submitted desc\",(sys.argv[1],)).fetchone(); print(r[0] if r else '')" "$1"; }
