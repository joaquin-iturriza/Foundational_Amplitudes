"""Replay send_check's refusals on the real sends of the last 7 days (.claude/.sent_figs): all were valid sends, so
none may be refused now. Run by .githooks/pre-commit on any commit touching .claude/hooks/send_check.py
(2026-12-03: a label guard tested only on hand-built cases refused real figures on first use). Resend is excluded:
a replayed send is by construction a resend."""
import os, sys, tempfile, time
import pytest

HOOKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".claude", "hooks")
sys.path.insert(0, HOOKS)
import send_check as sc  # noqa: E402

DAYS = 7
NOTES = []


def real_sends():
    out = {}
    for l in open(sc.SENT_STATE):
        f = l.split()
        if len(f) < 3 or not f[1].endswith(".png"):
            continue
        out[f[1]] = f          # latest record per basename
    return out


def index(bases):
    idx = {}
    for r, ds, fs in os.walk(sc.ROOT):
        ds[:] = [d for d in ds if d not in (".git", "worktrees", ".venv-cpu", "node_modules")]
        for f in fs:
            if f in bases:
                idx.setdefault(f, []).append(os.path.join(r, f))
    return idx


def replay():
    terms = sc.glossary()
    n, bad = 0, []
    sends = {b: f for b, f in real_sends().items() if time.time() - float(f[2]) <= DAYS * 86400}
    idx = index(set(sends))
    for base, f in sends.items():
        for p in idx.get(base, []):
            if sc._sha(p) != f[0]:
                continue
            n += 1
            # the caption of a valid send defined its legend; state-dependent checks (commit of the producer, layout record
            # of an older ps.save) cannot be replayed and are not asserted
            ti = {"files": [p], "caption": " ".join(sc.sent_entries(p) or [])}
            lg = [x for x in sc.legend_findings(ti, sc.ROOT)[0] if "committed" not in x and "layout.json" not in x]
            with open(sc.SENT_STATE) as fh, tempfile.NamedTemporaryFile("w", delete=False) as tf:
                tf.writelines(l for l in fh if len(l.split()) > 2 and float(l.split()[2]) < float(f[2]))
            real, sc.SENT_STATE = sc.SENT_STATE, tf.name      # label guard sees only the sends before this one
            try:
                lab = sc.label_findings(ti, sc.ROOT)
            finally:
                sc.SENT_STATE = real
                os.unlink(tf.name)
            found = sc.check(p, terms) + lg + (sc.objective_findings(ti, sc.ROOT) if sc.ylabels(p, "xlabel: ") else [])
            # the objective rule needs the x axis, which only the send's caption (not recorded) or an xlabel line holds
            # label findings are listed, not asserted: .sent_figs does not record a SEND_LABELS_OK send, so a sibling figure
            # with other arms (perevent_anchored_D) cannot be told from the refusal it replays
            NOTES.extend("%s: %s" % (base, x) for x in lab)
            bad += ["%s: %s" % (base, x) for x in found]
            break
    return n, bad


@pytest.mark.skipif(not os.path.exists(sc.SENT_STATE), reason="no .claude/.sent_figs (fresh checkout)")
def test_no_real_send_is_refused():
    n, bad = replay()
    print("replayed %d real sends; label findings (not asserted): %d" % (n, len(NOTES)))
    assert not bad, "send_check would refuse real sends:\n" + "\n".join(bad)


def test_plain_words_and_same_stem_resend(tmp_path, monkeypatch):
    """2026-12-03 misfires: plain-word entries and a redraw of a stem already sent (any age) pass; an undefined math symbol is refused."""
    from urllib.parse import quote
    for e in ("no preprocessing", "Maitre"):
        assert sc.plain_words(e)
    assert not sc.plain_words("$R$ as in eq. 3") and not sc.plain_words("$\\kappa_5$")
    st = tmp_path / "sent"
    st.write_text("aa target_zgggg_hist.png 1 bb cc %s\n" % quote("no preprocessing\n$R$ as in eq. 3\nMaitre"))
    monkeypatch.setattr(sc, "SENT_STATE", str(st))
    assert sc.stem_sent("/x/target_zgggg_row.pdf") == ["no preprocessing", "$R$ as in eq. 3", "Maitre"]
    assert sc.stem_sent("/x/newfig_zz.png") is None          # new figure: the entry and axes checks still apply
    ti = {"files": ["/x/target_zgggg_row.pdf"], "caption": "redraw"}
    assert sc.axes_findings(ti, "/x") == []
    assert sc.axes_findings({"files": ["/x/newfig_zz.png"], "caption": "a figure"}, "/x") != []
    assert not sc.defined_in("$\\kappa_5$ fit", "a caption")
    # another figure sharing only a prefix is not the same figure: its axes are still required
    for n in ("target_ee_tt_loop.png", "relm_kin_dist_ee_new.png"):
        assert sc.stem_sent("/x/" + n) is None and sc.axes_findings({"files": ["/x/" + n], "caption": "a figure"}, "/x") != []


if __name__ == "__main__":
    n, bad = replay()
    print("replayed %d, refused %d" % (n, len(bad)))
    print("\n".join(bad))
    sys.exit(1 if bad else 0)
