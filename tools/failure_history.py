#!/usr/bin/env python3
"""Failure history: each time Joaquin had to correct the work, by class, per ISO week (agent_redesign step 40).

    python3 tools/failure_history.py extract <out.txt> <session.jsonl>...
        his typed messages of the main sessions (no sidechains, meta, system/hook text, compaction summaries,
        interrupt markers), as "=== <timestamp> <uuid>\\n<text>", sorted, one per uuid
    python3 tools/failure_history.py weeks <rows.tsv> <msgs.txt> <spec_out.json> [--until YYYY-MM-DD]
        per-week counts of the classified rows (rows.tsv: timestamp uuid class pattern his_words cause_change; one
        row per failure a message names, read by hand from the extract) and of his messages; prints the table and
        writes the records of a tools/plot.py "metric" spec
        (x: days from 2026-11-01 to the week's Monday; the messages per week in its lower panel)

The classes are read by hand from each message, so a rerun extracts, a reader adds the new week's rows to rows.tsv,
then `weeks` counts and tools/plot.py draws.
"""
import collections, csv, datetime, json, os, re, sys

SKIP = ('<system-reminder', '<task-notification', '[SYSTEM', 'Stop hook', 'This session is being continued',
        '[Request interrupted', '<command-', '<local-command-', 'Caveat:')
CLASSES = {'a': 'work stopped or not reported', 'b': 'false or unchecked claim',
           'c': 'instruction not followed, narrowed or replaced', 'd': 'result or figure wrong or unreadable',
           'e': 'claimed fix did not hold', 'f': 'gate, hook or tool blocking legitimate work', 'g': 'other'}
START = '2026-11-01'   # first day of the record (a Sunday: ISO week 44 holds that one day)


def texts(c):
    if isinstance(c, str):
        yield c
    elif isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get('type') == 'text':
                yield b.get('text', '')


def extract(out, paths):
    seen = {}
    for path in paths:
        with open(path, 'rb') as f:
            for line in f:
                if b'"type":"user"' not in line and b'"type": "user"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get('type') != 'user' or r.get('isSidechain') or r.get('isMeta'):
                    continue
                for t in texts((r.get('message') or {}).get('content')):
                    if t.strip() and not t.lstrip().startswith(SKIP):
                        seen[r.get('uuid')] = (r.get('timestamp'), t.strip())
    with open(out, 'w') as o:
        for u, (ts, t) in sorted(seen.items(), key=lambda kv: kv[1][0]):
            o.write(f"=== {ts} {u}\n{t}\n")
    print(out, len(seen))


def week(d):
    y, w, _ = datetime.date.fromisoformat(d[:10]).isocalendar()
    return y, w


def week_label(y, w):
    mon = datetime.date.fromisocalendar(y, w, 1)
    lo, hi = max(mon, datetime.date.fromisoformat(START)), mon + datetime.timedelta(6)
    return f"{lo:%b} {lo.day}" + ("" if lo == hi else f"–{hi.day}" if lo.month == hi.month else f"–{hi:%b} {hi.day}")


def weeks(rows_path, msgs_path, spec_out, until):
    rows = list(csv.DictReader(open(rows_path), delimiter='\t'))
    rows = [r for r in rows if START <= r['timestamp'][:10] <= until]
    assert all(r['class'] in CLASSES for r in rows), 'a row with an unknown class'
    raw = open(msgs_path).read()
    msgs = [ts for ts in re.findall(r'^=== (\S+) \S+$', raw, re.M) if START <= ts[:10] <= until]
    W = sorted({week(d) for d in msgs} | {week(r['timestamp']) for r in rows})
    W = [w for w in W if w <= week(until)]
    n = collections.Counter((week(r['timestamp']), r['class']) for r in rows)
    m = collections.Counter(week(d) for d in msgs)
    print('week\t' + '\t'.join(CLASSES) + '\ttotal\tmessages')
    for w in W:
        print(f"{week_label(*w)}\t" + '\t'.join(str(n[(w, c)]) for c in CLASSES)
              + f"\t{sum(n[(w, c)] for c in CLASSES)}\t{m[w]}")
    print('all\t' + '\t'.join(str(sum(n[(w, c)] for w in W)) for c in CLASSES) + f"\t{len(rows)}\t{len(msgs)}")
    spec = json.load(open(spec_out)) if os.path.exists(spec_out) else {}
    x = {w: (datetime.date.fromisocalendar(*w, 1) - datetime.date.fromisoformat(START)).days for w in W}   # to its Monday
    spec['records'] = ([{'arm': c, 'x': x[w], 'y': n[(w, c)]} for w in W for c in CLASSES]
                       + [{'arm': 'messages', 'x': x[w], 'y': m[w], 'lower': True} for w in W])
    json.dump(spec, open(spec_out, 'w'), indent=1, ensure_ascii=False)
    return W, n, m


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['extract']:
        extract(a[1], a[2:])
    elif a[:1] == ['weeks']:
        until = a[a.index('--until') + 1] if '--until' in a else datetime.date.today().isoformat()
        weeks(a[1], a[2], a[3], until)
    else:
        sys.exit(__doc__)
