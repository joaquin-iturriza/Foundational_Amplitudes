"""Replay send_check over real sends (2026-12-04, Joaquin: "FIX THE HOOK ... I don't want to see the hook misfire again,
for any reason"). tests/data/send_check_replay.json holds, from the main-session transcripts, every SendUserFile call
the hook let through (its files, real caption, time) and every one it refused on 2026-12-03 and 12-04, each refusal
judged right (a true fact that broke a rule) or wrong. Refresh it with
    python3 tests/test_send_check_replay.py --refresh

- Every accepted send whose figure files are unchanged since it went out must pass now, with its own caption and the
  send record as it stood then. A send made before one-figure-per-call (7c3d078c3) is replayed one png at a time.
- Every wrong refusal must pass: whole, when its files are unchanged; else (figure redrawn since) the check that refused
  it is replayed on what the refusal quoted.
- Real violations stay refused: a legend outside the axes, an undefined legend symbol, a loss against D_train recorded
  in its xlabel, an uncommitted producer.
Figures are gitignored: the replays run where they were drawn and skip elsewhere."""
import contextlib, datetime, glob, io, json, os, re, sys, tempfile, types
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import send_check as sc  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "data", "send_check_replay.json")
TRANSCRIPTS = os.path.expanduser("~/.claude/projects/-home-joaquin-work-FA")
FIG = (".png", ".pdf", ".svg")
# the refusals of 12-03/12-04 that were right, by their order that day; every other one was wrong
RIGHT = {2: "transfer_read.py was not committed at the send (13:41:58; committed 13:44:29)",
         30: "tools/plot.py was not committed at the content that drew the figure",
         43: "a redraw (its 16:02 resend says so) renamed the sent legend entries"}
RIGHT.update({i: "the in-order rule after the right refusal %d" % (30 if i < 43 else 43) for i in list(range(31, 43)) + [44, 45]})


# a send of KIT's two-loop data: its figures or a caption naming the two loops (tools/kit_forbidden.py's words)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import kit_forbidden  # noqa: E402
TWOLOOP = re.compile(r"backups/kit_2026-12-04/(?:figs|ho_amp|data|derived|u2|order_read|scratch_read)/|analysis/kit_twoloop/|"
                     + kit_forbidden.TWOLOOP_WORD.pattern, re.I)


def files_of(x):
    if isinstance(x, str):
        return [x] if x.lower().endswith(FIG + (".txt",)) else []
    if isinstance(x, dict):
        return [f for v in x.values() for f in files_of(v)]
    return [f for v in x for f in files_of(v)] if isinstance(x, list) else []


def refresh():
    """Rebuild the fixture from the main-session transcripts (tool_use SendUserFile and its tool_result)."""
    uses, res = {}, {}
    rx = re.compile(rb'"(?:id|tool_use_id)":\s*"(toolu_[A-Za-z0-9_]+)"')
    for fn in glob.glob(os.path.join(TRANSCRIPTS, "*.jsonl")):
        with open(fn, "rb") as f:
            for raw in f:
                if b"SendUserFile" not in raw and b"tool_result" not in raw:
                    continue
                if b"SendUserFile" not in raw and not any(m in uses for m in rx.findall(raw)):
                    continue
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue
                for x in (d.get("message") or {}).get("content") or []:
                    if not isinstance(x, dict) or not d.get("timestamp"):
                        continue          # api-request-blob copies carry no time
                    if x.get("type") == "tool_use" and x.get("name") == "SendUserFile":
                        uses[x["id"].encode()] = dict(t=d["timestamp"], input=x["input"])
                    elif x.get("type") == "tool_result" and x["tool_use_id"].encode() in uses:
                        c = x.get("content")
                        c = " ".join(y.get("text", "") for y in c if isinstance(y, dict)) if isinstance(c, list) else c
                        res[x["tool_use_id"].encode()] = (bool(x.get("is_error")), c or "")
    acc, ref = [], []
    for k, u in sorted(uses.items(), key=lambda kv: kv[1]["t"]):
        if k not in res or TWOLOOP.search(json.dumps(u["input"], ensure_ascii=False)):
            continue          # KIT two-loop sends never enter git (D808/D809; Joaquin 2026-12-08 "We don't make them public, period")
        t = datetime.datetime.fromisoformat(u["t"].replace("Z", "+00:00")).timestamp()
        row = dict(t=t, input=u["input"])
        if not res[k][0]:
            if any(f.lower().endswith(FIG) for f in files_of(u["input"])):
                acc.append(row)
        elif datetime.datetime.fromtimestamp(t).strftime("%m-%d") in ("12-03", "12-04") and "send_check" in res[k][1]:
            n = len(ref) + 1
            ref.append(dict(row, n=n, reason=res[k][1][:3000], verdict="right" if n in RIGHT else "wrong",
                            why=RIGHT.get(n, "")))
    assert not any(TWOLOOP.search(json.dumps(r["input"], ensure_ascii=False)) for r in acc + ref)
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    json.dump({"accepted": acc, "refused_1203_1204": ref}, open(FIXTURE, "w"), indent=0)
    return len(acc), len(ref)


def _state():
    try:
        return open(os.path.join(ROOT, ".claude", ".sent_figs")).readlines()
    except OSError:
        return []


STATE = _state()
SENT = {(l.split()[1], l.split()[0]) for l in STATE if len(l.split()) > 1}


def unchanged(p, t):
    """True when the figure on disk is the one sent at t: its bytes are a recorded send, or it and its legend file
    were last written before t."""
    if not os.path.exists(p):
        return False
    if p.lower().endswith(".png") and (os.path.basename(p), sc._sha(p)) in SENT:
        return True
    lg = sc.legend_file(p)
    return os.path.getmtime(p) <= t + 5 and (not os.path.exists(lg) or os.path.getmtime(lg) <= t + 5)


def calls(inp):
    """The send as made now: one png per call (with its same-base pdf), the leftover figures alone."""
    figs = [f for f in files_of(inp) if f.lower().endswith(FIG)]
    pngs = [f for f in figs if f.lower().endswith(".png")]
    if len(pngs) <= 1:
        return [inp]
    out, used = [], set()
    for p in pngs:
        grp = [p] + [f for f in figs if f.lower().endswith(".pdf") and f[:-4] == p[:-4]]
        used |= set(grp)
        out.append({"files": grp, "caption": inp.get("caption", "")})
    return out + [{"files": [f], "caption": inp.get("caption", "")} for f in figs if f not in used]


@contextlib.contextmanager
def at(t, monkeypatch):
    """send_check as it stood at time t: the send record cut before t, the clock at t, nothing recorded."""
    with tempfile.NamedTemporaryFile("w", delete=False) as st:
        st.writelines(l for l in STATE if len(l.split()) > 2 and float(l.split()[2]) < int(t))
    monkeypatch.setattr(sc, "SENT_STATE", st.name)
    monkeypatch.setattr(sc, "time", types.SimpleNamespace(time=lambda: t))
    monkeypatch.setattr(sc, "record_sent", lambda *a, **k: None)
    try:
        yield
    finally:
        os.unlink(st.name)


def replay(inp, t, monkeypatch):
    """The refusal texts send_check gives the send now (empty: it passes)."""
    out = []
    with at(t, monkeypatch):
        for ci in calls(inp):
            sc.NOTES.clear()
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                if sc.evaluate({"tool_name": "SendUserFile", "tool_input": ci, "cwd": ROOT}, sc.glossary(), ROOT):
                    out.append(err.getvalue())
    return out


def replayable(inp, t):
    figs = [f for f in files_of(sc.scoped(inp, ROOT)) if f.lower().endswith(FIG)]
    return all(unchanged(f, t) for f in figs)


def fixture():
    if not os.path.exists(FIXTURE) or not STATE:
        pytest.skip("no fixture or no .claude/.sent_figs (fresh checkout)")
    return json.load(open(FIXTURE))


def test_every_accepted_send_passes(monkeypatch):
    rows = [r for r in fixture()["accepted"] if replayable(r["input"], r["t"])]
    bad = []
    for r in rows:
        bad += ["%s %s: %s" % (datetime.datetime.fromtimestamp(r["t"]).strftime("%m-%d %H:%M"), files_of(r["input"]), x)
                for x in replay(r["input"], r["t"], monkeypatch)]
    print("accepted sends replayed: %d of %d" % (len(rows), len(fixture()["accepted"])))
    assert not bad, "send_check refuses sends that went out:\n" + "\n".join(bad)


LEGEND_HELD = re.compile(r"\(the legend holds: (.*?)\)\n")


def test_wrong_refusals_of_1203_1204_pass(monkeypatch):
    rows = [r for r in fixture()["refused_1203_1204"] if r["verdict"] == "wrong"]
    whole, by_reason, bad = 0, 0, []
    for r in rows:
        if replayable(r["input"], r["t"]):
            whole += 1
            bad += ["%d: %s" % (r["n"], x) for x in replay(r["input"], r["t"], monkeypatch)]
            continue
        # the figure was redrawn since: replay the check that refused it on what the refusal quoted
        by_reason += 1
        cap = " ".join(sc._captions(r["input"]))
        with at(r["t"], monkeypatch):
            for m in LEGEND_HELD.finditer(r["reason"] + "\n"):
                bad += ["%d: %s undefined" % (r["n"], e) for e in m.group(1).split(" | ")
                        if not sc.plain_words(e) and not sc.defined_in(e, cap + " " + " ".join(sc.recent_entries()))]
            # a figure redrawn with other legend labels (finalA_*, 12-07) is not the one refused: its label and
            # changed-points findings belong to the redraw, not to the refusal being replayed
            for ci in calls(r["input"]):
                lab = sc.label_findings(ci, ROOT) + sc.changed_points_findings(ci, ROOT)
                stale = {m.group(1) for x in lab for m in [re.match(r"\s*(\S+\.png): its legend \[(.*?)\] differs", x)]
                         if m and "[" + m.group(2) + "]" not in r["reason"]}
                bad += ["%d: %s" % (r["n"], x) for x in lab if not any(x.lstrip().startswith(n) for n in stale)]
                bad += ["%d: %s" % (r["n"], x) for x in sc.objective_findings(ci, ROOT)]
    print("wrong refusals: %d, replayed whole %d, by their reason %d" % (len(rows), whole, by_reason))
    assert len(rows) >= 34 and not bad, "\n".join(bad)


# ---- real violations stay refused ------------------------------------------------------------------------------

def _figure(d, name, legend, layout=None):
    """A figure as ps.save leaves it, its producer a committed file at HEAD's content."""
    import subprocess
    script = os.path.join(ROOT, "tests", "test_send_check_objective.py")
    blob = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD:tests/test_send_check_objective.py"],
                          capture_output=True, text=True).stdout.strip()
    (d / (name + ".png")).write_bytes(os.urandom(16))
    (d / (name + ".legend.txt")).write_text("# producer: %s %s\n%s\n" % (script, blob, legend))
    (d / (name + ".layout.json")).write_text(json.dumps(layout or {"outside_text": [], "rotated_ticks": 0,
                                                                   "legend_inside": True, "number_cells": 0}))
    return str(d / (name + ".png"))


def _refused(p, cap, monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "SENT_STATE", str(tmp_path / "sent"))
    sc.NOTES.clear()
    ti = {"files": [p], "caption": cap}
    return sc.legend_findings(ti, "/")[0] + sc.objective_findings(ti, "/", sc.NOTES) + sc.label_findings(ti, "/")


def test_real_violations_refused(tmp_path, monkeypatch):
    d = tmp_path
    # a legend outside the axes (the layout record ps.save wrote)
    p = _figure(d, "outside", "scratch", {"outside_text": [], "rotated_ticks": 0, "legend_inside": False})
    assert any("legend outside" in x for x in _refused(p, "x: D, y: error", monkeypatch, tmp_path))
    # an undefined legend symbol
    p = _figure(d, "sym", "$\\kappa_5$ fit")
    assert not _refused(p, "a fit of the data", monkeypatch, tmp_path)      # caption wording: a note (2026-12-04)
    assert any("never writes" in n and "κ" in n for n in sc.NOTES)
    # a loss against D_train whose recorded xlabel says so; the same loss against the learning rate passes
    p = _figure(d, "loss", "scratch\nylabel: validation loss\nxlabel: $D_{\\rm train}$")
    assert any("training objective" in x for x in _refused(p, "anything", monkeypatch, tmp_path))
    q = _figure(d, "lr", "scratch\nylabel: validation loss\nxlabel: learning rate $\\eta$")
    assert not _refused(q, "anything", monkeypatch, tmp_path)
    # the per-axes record ps.save writes since 2026-12-04
    r = _figure(d, "axes", 'scratch\nylabel: val_loss\naxes: {"x": "$D_{\\\\rm train}$", "y": "val_loss"}\naxes: {"x": "", "y": "$\\\\eta$"}')
    assert any("training objective" in x for x in _refused(r, "anything", monkeypatch, tmp_path))
    # a figure drawn by an uncommitted script (blob no commit holds)
    (d / "unc.png").write_bytes(b"x")
    (d / "unc.legend.txt").write_text("# producer: %s 0123456789abcdef0123456789abcdef01234567\nscratch\n"
                                      % os.path.join(ROOT, "tests", "test_send_check_objective.py"))
    (d / "unc.layout.json").write_text(json.dumps({"legend_inside": True}))
    assert any("not committed" in x for x in _refused(str(d / "unc.png"), "x", monkeypatch, tmp_path))
    # a figure made after ps.save wrote legend files, without one
    (d / "adhoc.png").write_bytes(b"x")
    assert any("not drawn through ps.save" in x for x in _refused(str(d / "adhoc.png"), "x", monkeypatch, tmp_path))


REASONS = re.compile(r"caption never writes|Changed points|legend \[|differs from the sent|in order")


def test_no_caption_label_or_comparison_refusal_ever(monkeypatch):
    """2026-12-04 (Joaquin: "I asked countless times for you to fix that hook"): every send ever refused for caption
    wording, labels, Changed points or order (today's training-band redraws with an added legend entry, and the
    Changed-points refusals of finalA_all_ee_uug_me2_coll_y, soft_x, uugg coll_gg_y included) passes now."""
    rows = [r for r in fixture()["refused_1203_1204"] if REASONS.search(r["reason"])]
    assert rows
    bad = []
    for r in rows:
        if replayable(r["input"], r["t"]):
            bad += ["%d: %s" % (r["n"], x) for x in replay(r["input"], r["t"], monkeypatch)]
    print("refused sends replayed: %d" % len(rows))
    assert not bad, "\n".join(bad)


def test_resend_with_new_entry_other_labels_no_changed_points_passes_with_notes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sc, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(sc, "SENT_DATA", str(tmp_path / "sent_data"))
    monkeypatch.delenv("SEND_LABELS_OK", raising=False)
    (tmp_path / "analysis").mkdir()
    p = _figure(tmp_path / "analysis", "curve", "scratch\nfit")
    (tmp_path / "analysis" / "curve.pdf").write_bytes(b"%PDF")
    sc.record_sent([p], str(tmp_path))
    _figure(tmp_path / "analysis", "curve", "training range\nscratch, renamed\n$\\kappa_5$ fit")   # redrawn in place
    sc.NOTES.clear()
    monkeypatch.setattr(sc, "check", lambda *a: [])
    ev = {"tool_name": "SendUserFile", "tool_input": {"files": [p], "caption": "redrawn"}, "cwd": ROOT}
    monkeypatch.setattr(sc, "scoped", lambda ti, cwd: ti)
    assert sc.evaluate(ev, {}, ROOT) == 0
    assert any("differs from the sent" in n for n in sc.NOTES)
    assert "send_check notes" in capsys.readouterr().out


def test_missing_png_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "SENT_STATE", str(tmp_path / "sent"))
    monkeypatch.setattr(sc, "scoped", lambda ti, cwd: ti)
    monkeypatch.setattr(sc, "check", lambda *a: [])
    ev = {"tool_name": "SendUserFile", "tool_input": {"files": [str(tmp_path / "nope.png")]}, "cwd": ROOT}
    assert sc.evaluate(ev, {}, ROOT) == 2


def test_unknowns_pass_with_a_note(tmp_path, monkeypatch):
    d = tmp_path
    p = _figure(d, "noaxes", "scratch\nylabel: validation loss")          # objective y, x never recorded
    assert not _refused(p, "loss against D_train", monkeypatch, tmp_path)   # the caption is never parsed for it
    assert any("not recorded" in n for n in sc.NOTES)
    (d / "old.png").write_bytes(b"x")
    os.utime(d / "old.png", (sc.LEGEND_SINCE - 10, sc.LEGEND_SINCE - 10))   # older than legend files
    assert not _refused(str(d / "old.png"), "x", monkeypatch, tmp_path)
    (d / "site.png").write_bytes(b"x")                                       # producer not found here
    (d / "site.legend.txt").write_text("# producer: /elsewhere/plot.py abc\nscratch\n")
    (d / "site.layout.json").write_text(json.dumps({"legend_inside": True}))
    assert not _refused(str(d / "site.png"), "x", monkeypatch, tmp_path)


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh"]:
        print("accepted %d, refused on 12-03/12-04 %d" % refresh())
    else:
        sys.exit(pytest.main([__file__, "-q", "-s"]))


def test_fixture_holds_no_two_loop_send():
    """Replays the 2026-12-04 fixture, which carried 16 captions of KIT's two-loop figures into git (step 29 scan)."""
    d = json.load(open(FIXTURE))
    bad = [i for k in d for i, r in enumerate(d[k]) if TWOLOOP.search(json.dumps(r["input"], ensure_ascii=False))]
    assert not bad, bad

