"""tools/commit_own.py and .claude/hooks/edit_owner.py: a commit carries only its study's lines (agent_redesign
2026-12-20; replays the c1815296c and 3f942ec31 shapes: one study's commit took another's results.tex lines and
STUDIES.md section)."""
import json, os, shutil, subprocess, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import commit_own as co  # noqa: E402

STUDIES = ("# Studies\n\n## loop_r: a\n\n- folder: analysis/loop_r/\n- status: running\n\n"
           "## kit_benchmark: b\n\n- folder: analysis/kit_benchmark/\n- status: running\n")
TEX = "".join("para %d line\n\n" % i for i in range(10))


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    (r / "tools").mkdir(parents=True)
    (r / "docs").mkdir()
    (r / "hooks").mkdir()
    shutil.copy(os.path.join(ROOT, "tools", "commit_own.py"), r / "tools")
    (r / "STUDIES.md").write_text(STUDIES)
    (r / "docs" / "results.tex").write_text(TEX)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    os.environ.update(env)
    g = lambda *a: subprocess.run(["git", "-C", str(r)] + list(a), check=True, capture_output=True, text=True).stdout
    g("init", "-q", "-b", "trunk")
    g("config", "core.hooksPath", str(r / "hooks"))
    g("add", ".")
    g("commit", "-qm", "base")
    metas = tmp_path / "proj" / "sess" / "subagents"
    metas.mkdir(parents=True)

    def agent(aid, desc, parent=None):
        p = metas / ("agent-%s.meta.json" % aid)
        p.write_text(json.dumps({"description": desc, "parentAgentId": parent}))
        return str(p)
    return r, g, agent


def edit(r, path, old, new, aid, meta):
    """an Edit by agent `aid` and its hook record (region = the lines the new text occupies)"""
    p = r / path
    t = p.read_text()
    assert t.count(old) == 1
    t2 = t.replace(old, new)
    p.write_text(t2)
    start = t2[:t2.index(new)].count("\n")
    reg = set(range(start, start + max(1, new.count("\n"))))
    co.record(path, aid, reg, root=str(r), agent_meta=meta)


def test_two_studies_one_file(repo):
    r, g, agent = repo
    a, b = agent("a1", "loop_r: worker"), agent("b1", "kit_benchmark: worker")
    edit(r, "docs/results.tex", "para 2 line\n", "para 2 LOOP_R\n", "a1", a)
    edit(r, "docs/results.tex", "para 7 line\n", "para 7 KIT\nmore KIT\n", "b1", b)
    names = co.study_names(str(r))
    assert co.foreign("docs/results.tex", "kit_benchmark", names, str(r))       # a plain commit would carry loop_r's
    rc, out = co.commit("kit_benchmark", [], "kit_benchmark: x", ["docs/results.tex"], root=str(r))
    assert rc == 0, out
    committed = g("show", "HEAD:docs/results.tex")
    assert "KIT" in committed and "LOOP_R" not in committed
    assert "LOOP_R" in (r / "docs" / "results.tex").read_text()
    assert "loop_r" in out                                                        # what it left is listed
    assert g("diff", "--cached", "--name-only") == ""                             # the real index follows HEAD
    assert co.foreign("docs/results.tex", "loop_r", names, str(r)) == []
    rc, out = co.commit("loop_r", [], "loop_r: y", ["docs/results.tex"], root=str(r))
    assert rc == 0 and g("status", "--porcelain", "docs/results.tex") == ""


def test_adjacent_insertions_split(repo):
    r, g, agent = repo
    a, b = agent("a1", "loop_r: w"), agent("b1", "kit_benchmark: w")
    edit(r, "docs/results.tex", "para 4 line\n", "para 4 line\nA1\n", "a1", a)
    edit(r, "docs/results.tex", "A1\n", "A1\nB1\n", "b1", b)
    rc, out = co.commit("kit_benchmark", [], "kit_benchmark: x", ["docs/results.tex"], root=str(r))
    assert rc == 0, out
    c = g("show", "HEAD:docs/results.tex")
    assert "B1" in c and "A1" not in c


def test_race_claimed_by_own_hook(repo):
    r, g, agent = repo
    a, b = agent("a1", "loop_r: w"), agent("b1", "kit_benchmark: w")
    p = r / "docs" / "results.tex"
    p.write_text(p.read_text().replace("para 1 line\n", "A\n").replace("para 8 line\n", "B\n"))
    lines = p.read_text().splitlines()
    co.record("docs/results.tex", "a1", {lines.index("A")}, root=str(r), agent_meta=a)   # A's hook first
    rec = co.load("docs/results.tex", str(r))
    assert rec["own"][lines.index("B")] == "?"
    co.record("docs/results.tex", "b1", {lines.index("B")}, root=str(r), agent_meta=b)   # B's hook claims its line
    rec = co.load("docs/results.tex", str(r))
    assert rec["own"][lines.index("B")] == "b1" and rec["own"][lines.index("A")] == "a1"


def test_bash_write_beside_another_study(repo):
    r, g, agent = repo
    a = agent("a1", "loop_r: w")
    edit(r, "docs/results.tex", "para 2 line\n", "para 2 LOOP_R\n", "a1", a)
    p = r / "docs" / "results.tex"
    p.write_text(p.read_text().replace("para 9 line\n", "SED\n"))         # no hook ran
    rc, out = co.commit("kit_benchmark", [], "kit_benchmark: x", ["docs/results.tex"], root=str(r))
    assert rc == 1 and "nothing of kit_benchmark" in out
    rc, out = co.commit("kit_benchmark", ["?"], "kit_benchmark: x", ["docs/results.tex"], root=str(r))
    c = g("show", "HEAD:docs/results.tex")
    assert rc == 0 and "SED" in c and "LOOP_R" not in c
    assert "Studies: ?" in g("log", "-1", "--format=%B")


def test_unrecorded_file_goes_whole(repo):
    r, g, agent = repo
    (r / "docs" / "results.tex").write_text(TEX + "new analysis/loop_r/f.pdf\n")   # results.tex: attributed by its folder
    names = co.study_names(str(r))
    assert co.foreign("docs/results.tex", "loop_r", names, str(r)) == []


def test_studies_sections(repo):
    r, g, agent = repo
    p = r / "STUDIES.md"
    p.write_text(p.read_text().replace("- status: running\n\n## kit", "- status: held\n\n## kit")
                 .replace("b\n\n- folder: analysis/kit_benchmark/\n- status: running", "b\n\n- folder: analysis/kit_benchmark/\n- status: done")
                 + "\n## new_one: c\n\n- status: running\n")
    names = co.study_names(str(r))
    assert co.foreign("STUDIES.md", "loop_r", names, str(r))
    rc, out = co.commit("kit_benchmark", [], "STUDIES kit_benchmark: done", ["STUDIES.md"], root=str(r))
    assert rc == 0, out
    c = g("show", "HEAD:STUDIES.md")
    assert "status: done" in c and "status: held" not in c and "new_one" not in c
    rc, out = co.commit("new_one", [], "new_one: section", ["STUDIES.md"], root=str(r))
    assert rc == 0 and g("show", "HEAD:STUDIES.md").rstrip().endswith("- status: running"), out
    assert "new_one" in g("show", "HEAD:STUDIES.md") and "status: held" not in g("show", "HEAD:STUDIES.md")


def test_hook_refusal_commits_nothing(repo):
    r, g, agent = repo
    h = r / "hooks" / "pre-commit"
    h.write_text("#!/bin/sh\necho refused-by-test; exit 1\n")
    h.chmod(0o755)
    head = g("rev-parse", "HEAD")
    (r / "docs" / "results.tex").write_text(TEX + "x analysis/loop_r/f.pdf\n")
    rc, out = co.commit("loop_r", [], "loop_r: x", ["docs/results.tex"], root=str(r))
    assert rc == 1 and "refused-by-test" in out and g("rev-parse", "HEAD") == head
    assert g("diff", "--cached", "--name-only") == ""


def test_resolution(repo):
    r, g, agent = repo
    names = co.study_names(str(r))
    w = agent("w1", "loop_r: fresh worker")
    ne = agent("n1", "Review results.tex backlog", parent="w1")
    up = agent("u1", "Fix prune_site race crash")
    assert co.resolve("n1", names, str(r), ne) == "loop_r"
    assert co.resolve("u1", names, str(r), up) == "agent:u1"
    assert co.resolve("main", names) == "main"


def test_subject_study():
    names = {"kit_benchmark", "loop_r"}
    assert co.subject_study("STUDIES kit_benchmark: words-check recorded; step 35", names) == "kit_benchmark"
    assert co.subject_study("loop_r: step 28", names) == "loop_r"
    assert co.subject_study("archive_runs.sh: a family", names) is None


def test_hook_reads_structured_patch(repo, tmp_path):
    r, g, agent = repo
    meta = agent("k1", "kit_benchmark: w")
    p = r / "docs" / "results.tex"
    p.write_text(p.read_text().replace("para 3 line\n", "para 3 NEW\n"))
    inp = {"tool_name": "Edit", "agent_id": "k1", "session_id": "sess",
           "transcript_path": str(tmp_path / "proj" / "sess.jsonl"),
           "tool_input": {"file_path": str(p)},
           "tool_response": {"structuredPatch": [{"oldStart": 6, "oldLines": 3, "newStart": 6, "newLines": 3,
                                                  "lines": [" ", "-para 3 line", "+para 3 NEW", " "]}]}}
    out = subprocess.run([sys.executable, os.path.join(ROOT, ".claude", "hooks", "edit_owner.py")],
                         input=json.dumps(inp), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    rec = co.load("docs/results.tex", str(r))
    assert rec["own"][6] == "k1" and rec["own"][0] is None
    assert co.resolve("k1", co.study_names(str(r)), str(r)) == "kit_benchmark"


def test_study_commits_reads_trailer_list_and_studies_subject(repo, monkeypatch):
    r, g, agent = repo
    import outbox
    monkeypatch.setattr(outbox, "GIT", str(r))
    monkeypatch.setattr(outbox, "ROOT", ROOT)
    base = g("rev-parse", "HEAD").strip()
    (r / "a.py").write_text("1")
    g("add", "a.py")
    g("commit", "-qm", "STUDIES kit_benchmark: words-check recorded")
    (r / "a.py").write_text("2")
    g("commit", "-qam", "loop_r: x", "-m", "Studies: kit_benchmark")
    (r / "a.py").write_text("3")
    g("commit", "-qam", "hp_defaults: y")
    other = g("rev-parse", "--short=9", "HEAD").strip()
    (r / "plan").mkdir()
    (r / "plan" / "commit_studies.txt").write_text("# x\n%s kit_benchmark its STUDIES lines\n" % other)
    got = outbox.study_commits("kit_benchmark", base)
    assert len(got) == 3 and other in got
    assert outbox.study_commits("kit_benchmark", g("rev-parse", "HEAD").strip()) == []   # listed, before the base


def test_needs_worker_lists_old_uncommitted_lines(repo, monkeypatch):
    r, g, agent = repo
    import needs_worker
    a = agent("a1", "loop_r: w")
    edit(r, "docs/results.tex", "para 2 line\n", "para 2 LOOP_R\n", "a1", a)
    monkeypatch.setattr(needs_worker, "ROOT", str(r))
    assert needs_worker.uncommitted(set()) == []                      # a fresh record waits
    rec = co.store_path("docs/results.tex", str(r))
    os.utime(rec, (0, 0))
    got = needs_worker.uncommitted(set())
    assert len(got) == 1 and got[0][1].startswith("loop_r: 1 uncommitted line(s) in docs/results.tex")
    assert needs_worker.uncommitted({"loop_r"}) == []                 # a live worker of it commits them


def test_directory_commit_takes_untracked_and_unrecorded(repo):
    r, g, agent = repo
    (r / "analysis" / "loop_r").mkdir(parents=True)
    (r / "analysis" / "loop_r" / "fig.py").write_text("x = 1\n")
    rc, out = co.commit("loop_r", [], "loop_r: x", ["analysis/loop_r"], root=str(r))
    assert rc == 0, out
    assert "x = 1" in g("show", "HEAD:analysis/loop_r/fig.py")


def test_whole_checkout_commit_refused(repo):
    r, g, agent = repo
    (r / "other.py").write_text("y = 2\n")
    head = g("rev-parse", "HEAD")
    rc, out = co.commit("loop_r", [], "loop_r: x", ["."], root=str(r))
    assert rc == 2 and "name the paths" in out and g("rev-parse", "HEAD") == head


def test_new_file_commit_leaves_index_matching_head(repo):
    """a new file committed by commit_own was in HEAD but absent from the real index (update-index without --add
    failed): `git diff --cached` showed a staged deletion that a plain commit would have committed"""
    r, g, agent = repo
    (r / "new.py").write_text("x = 1\n")
    (r / "other.py").write_text("staged by another agent\n")
    g("add", "other.py")
    rc, out = co.commit("loop_r", [], "loop_r: x", ["new.py"], root=str(r))
    assert rc == 0, out
    assert g("diff", "--cached", "--name-status").split() == ["A", "other.py"]   # theirs kept, nothing of ours


def test_needs_worker_lists_staged_deletion_of_file_on_disk(repo, monkeypatch):
    r, g, agent = repo
    import needs_worker
    monkeypatch.setattr(needs_worker, "ROOT", str(r))
    assert needs_worker.staged_deletions() == []
    g("rm", "-q", "--cached", "docs/results.tex")
    got = needs_worker.staged_deletions()
    assert len(got) == 1 and "docs/results.tex" in got[0][1]


FIG = ("\\begin{figure}[H]\n  \\includegraphics{../analysis/%s/f.pdf}\n  \\caption{%s}\n  \\label{fig:%s}\n\\end{figure}\n\n")


def test_results_tex_other_studys_hunks_left_out(repo):
    """replays d47bb1723 / e3438e55d: ft_edge's commit of results.tex carried finetune_mechanism's unrecorded hunks"""
    r, g, agent = repo
    p = r / "docs" / "results.tex"
    p.write_text(TEX + FIG % ("kit_benchmark", "old kit", "kit_a") + "\\paragraph{p}\\label{par:ftm_x} text\n"
                 "% src: analysis/kit_benchmark/t.py\n\n" + FIG % ("loop_r", "old loop", "loop_a"))
    g("add", "."); g("commit", "-qm", "base2")
    t = p.read_text()
    t = t.replace("old kit", "NEW KIT").replace("par:ftm_x} text", "par:ftm_x} NEW KIT par").replace("old loop", "NEW LOOP")
    t = t.replace("para 3 line\n", "para 3 line\nunmarked words\n")
    p.write_text(t)                                   # no hook record: Bash writes, as in both misfires
    rc, out = co.commit("loop_r", [], "loop_r: x", ["docs/results.tex"], root=str(r))
    assert rc == 0, out
    c = g("show", "HEAD:docs/results.tex")
    assert "NEW LOOP" in c and "NEW KIT" not in c and "unmarked" not in c
    assert "unattributed" in out and "kit_benchmark" in out          # what it left out is named
    assert "NEW KIT" in p.read_text()


def test_status_skips_ignored_file(repo):
    """an edited file under a gitignored path (backups/status_*.txt) is not an uncommitted line to commit"""
    r, g, agent = repo
    a = agent("a1", "loop_r: worker")
    (r / ".gitignore").write_text("/backups/\n")
    (r / "backups").mkdir()
    (r / "backups" / "s.txt").write_text("x\n")
    co.record("backups/s.txt", "a1", {0}, root=str(r), agent_meta=a)
    edit(r, "docs/results.tex", "para 2 line\n", "para 2 LOOP_R\n", "a1", a)
    assert [p for p, _, _ in co.status(str(r))] == ["docs/results.tex"]


def test_results_tex_shared_folder_goes_to_committing_study(repo):
    """replays the ft_edge misfire: meeting_plan shares `- folder: analysis/ft_edge/`, so ft_edge's `?` lines were
    'names meeting_plan'"""
    r, g, agent = repo
    (r / "STUDIES.md").write_text(STUDIES + "\n## ft_edge: c\n\n- folder: analysis/ft_edge/\n"
                                  "\n## meeting_plan: d\n\n- folder: analysis/ft_edge/\n")
    p = r / "docs" / "results.tex"
    p.write_text(TEX + FIG % ("ft_edge", "old", "ftedge_a"))
    g("add", "."); g("commit", "-qm", "base2")
    p.write_text(p.read_text().replace("old", "NEW FTEDGE"))
    rc, out = co.commit("ft_edge", [], "ft_edge: x", ["docs/results.tex"], root=str(r))
    assert rc == 0, out
    assert "NEW FTEDGE" in g("show", "HEAD:docs/results.tex") and "meeting_plan" not in out


def _blob(r, path):
    return subprocess.run(["git", "-C", str(r), "show", "HEAD:" + path], check=True, capture_output=True).stdout


def test_binary_and_crlf_files_reach_git_byte_for_byte(repo):
    """the damage: text-mode reads turned CR bytes into LF, so a committed PNG/PDF did not open"""
    r, g, agent = repo
    png = b"\x89PNG\r\n\x1a\n\x00\x00\r\rIDAT\xff\xfe\r\n\x00"
    crlf = b"a\r\nb\r\n\xff\xfe bad utf8\r\n"
    (r / "new.png").write_bytes(png)
    (r / "t.txt").write_bytes(crlf)
    rc, out = co.commit("loop_r", [], "loop_r: x", ["new.png", "t.txt"], root=str(r))
    assert rc == 0, out
    assert _blob(r, "new.png") == png and _blob(r, "t.txt") == crlf
    png2 = png + b"\r\x00more\r\n"                                   # modified
    (r / "new.png").write_bytes(png2)
    rc, out = co.commit("loop_r", [], "loop_r: y", ["new.png"], root=str(r))
    assert rc == 0, out
    assert _blob(r, "new.png") == png2
    (r / "new.png").unlink()                                         # deleted
    rc, out = co.commit("loop_r", [], "loop_r: z", ["new.png"], root=str(r))
    assert rc == 0, out
    assert g("ls-tree", "HEAD", "--name-only").split().count("new.png") == 0


def test_recorded_binary_goes_whole_and_text_crlf_splits_by_lines(repo, tmp_path):
    r, g, agent = repo
    a, b = agent("a1", "loop_r: worker"), agent("b1", "kit_benchmark: worker")
    (r / "d.bin").write_bytes(b"x\r\n\x00y\r\n")
    g("add", "d.bin")
    g("commit", "-qm", "bin")
    new = b"x\r\n\x00y\r\nz\r\n"
    (r / "d.bin").write_bytes(new)
    co.record("d.bin", "b1", {2}, root=str(r), agent_meta=b)          # another study's record on a binary: whole anyway
    rc, out = co.commit("loop_r", ["kit_benchmark"], "loop_r: bin", ["d.bin"], root=str(r))
    assert rc == 0, out
    assert _blob(r, "d.bin") == new
    (r / "c.txt").write_bytes(b"1\r\n2\r\n3\r\n")
    g("add", "c.txt")
    g("commit", "-qm", "crlf")
    (r / "c.txt").write_bytes(b"1\r\n2a\r\n3\r\n4\r\n")
    co.record("c.txt", "a1", {1}, root=str(r), agent_meta=a)
    co.record("c.txt", "b1", {3}, root=str(r), agent_meta=b)
    rc, out = co.commit("loop_r", [], "loop_r: crlf", ["c.txt"], root=str(r))
    assert rc == 0, out
    assert _blob(r, "c.txt") == b"1\r\n2a\r\n3\r\n"                   # only its own lines, CRs intact


def test_staged_and_changed_on_disk_commits_disk_content(repo):
    r, g, agent = repo
    (r / "s.bin").write_bytes(b"v1\r\x00")
    g("add", "s.bin")
    (r / "s.bin").write_bytes(b"v2\r\x00\r")
    rc, out = co.commit("loop_r", [], "loop_r: s", ["s.bin"], root=str(r))
    assert rc == 0, out
    assert _blob(r, "s.bin") == b"v2\r\x00\r"


def test_binary_recorded_to_another_study_is_left_out_without_with(repo):
    r, g, agent = repo
    b = agent("b1", "kit_benchmark: worker")
    (r / "d.bin").write_bytes(b"x\r\n\x00y\r\n")
    g("add", "d.bin")
    g("commit", "-qm", "bin")
    (r / "d.bin").write_bytes(b"x\r\n\x00y\r\nz\r\n")
    co.record("d.bin", "b1", {2}, root=str(r), agent_meta=b)
    names = co.study_names(str(r))
    assert co.foreign("d.bin", "loop_r", names, str(r))
    rc, out = co.commit("loop_r", [], "loop_r: bin", ["d.bin"], root=str(r))
    assert rc == 1 and "kit_benchmark" in out
    assert _blob(r, "d.bin") == b"x\r\n\x00y\r\n"


def test_unreadable_file_is_not_a_deletion(repo):
    r, g, agent = repo
    if os.geteuid() == 0:
        pytest.skip("root reads mode 000")
    (r / "u.py").write_text("x = 1\n")
    g("add", "u.py")
    g("commit", "-qm", "u")
    (r / "u.py").chmod(0)
    try:
        with pytest.raises(PermissionError):
            co.commit("loop_r", [], "loop_r: u", ["u.py"], root=str(r))
    finally:
        (r / "u.py").chmod(0o644)
    assert _blob(r, "u.py") == b"x = 1\n"
    assert co.read_text(str(r / "absent")) is None


def test_mode_change_is_committed_alone_and_with_content(repo):
    r, g, agent = repo
    (r / "m.sh").write_text("echo 1\n")
    g("add", "m.sh")
    g("commit", "-qm", "m")
    (r / "m.sh").chmod(0o755)
    rc, out = co.commit("loop_r", [], "loop_r: mode", ["m.sh"], root=str(r))
    assert rc == 0, out
    assert g("ls-tree", "HEAD", "m.sh").split()[0] == "100755"
    (r / "m.sh").chmod(0o644)
    (r / "m.sh").write_text("echo 2\n")
    rc, out = co.commit("loop_r", [], "loop_r: mode2", ["m.sh"], root=str(r))
    assert rc == 0, out
    assert g("ls-tree", "HEAD", "m.sh").split()[0] == "100644" and _blob(r, "m.sh") == b"echo 2\n"
    (r / "n.sh").write_text("echo\n")                                # a new executable
    (r / "n.sh").chmod(0o755)
    assert co.commit("loop_r", [], "loop_r: new", ["n.sh"], root=str(r))[0] == 0
    assert g("ls-tree", "HEAD", "n.sh").split()[0] == "100755"


def test_symlink_refused(repo):
    r, g, agent = repo
    os.symlink("STUDIES.md", r / "link")
    head = g("rev-parse", "HEAD")
    rc, out = co.commit("loop_r", [], "loop_r: l", ["link"], root=str(r))
    assert rc == 2 and "symlink" in out and g("rev-parse", "HEAD") == head


def test_directory_commit_takes_non_ascii_names(repo):
    r, g, agent = repo
    (r / "analysis" / "loop_r").mkdir(parents=True)
    (r / "analysis" / "loop_r" / "été.py").write_text("x = 1\n")
    rc, out = co.commit("loop_r", [], "loop_r: x", ["analysis/loop_r"], root=str(r))
    assert rc == 0, out
    assert "x = 1" in g("-c", "core.quotepath=off", "show", "HEAD:analysis/loop_r/été.py")


def test_reopened_study_note(capsys):
    # f37619089, 2026-12-18: finetune_mechanism reopened on what D561 had settled under selective_rescale
    co.settled_note("finetune_mechanism", "f37619089")
    assert "D561" in capsys.readouterr().out
    co.settled_note("agent_redesign", "f37619089")
    assert capsys.readouterr().out == ""
