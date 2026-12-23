#!/usr/bin/env python3
"""A commit carries only its study's lines (agent_redesign 2026-12-20; design commit_own_design.md, design reviewed
PASS). Many agents edit one checkout; `git commit -- <path>` takes the whole working file, so a study's commit carried
other studies' unfinished hunks (6f2e5cade, 56fadd525, bb4141121, c1815296c, 3f942ec31) and reviews keyed by study
saw them under the wrong one.

Who wrote a line: .claude/hooks/edit_owner.py (PostToolUse Edit|MultiEdit|Write) keeps, per file, a snapshot and an
owner per line plus `gap` owners (who deleted lines at a position) in <git-dir>/fa_owners/. An owner is an agent id
or `main`; it resolves to a study through the agent's meta file (its description's first word when that is a
STUDIES.md section, else its parentAgentId's study, upward), else stays `agent:<id>`. Lines no tracked edit wrote
(a Bash write, a racing edit no hook claimed) are `?`. STUDIES.md needs no record: a line belongs to its section
(deleted lines to their section at HEAD; the preamble to `_head`).

    python3 tools/commit_own.py <study> [--with <study|agent:<id>|main|?>]... -m "<study>: ..." -- <paths>
    python3 tools/commit_own.py --status          uncommitted lines per owner, per file

Each path's new content is HEAD plus the HEAD->worktree blocks whose owners are all <study> or --with names (a pure
insertion splits by owner; a block mixing owners is left whole and listed). `?` lines go only in a file with no
other owner's lines, else they need --with ?. A file no edit hook recorded goes whole (today's behaviour). The commit
is built in a temporary index and made with commit-tree + a compare-and-swap ref update (a forward move: the history
hook passes it), after the pre-commit and commit-msg hooks ran on that index; a HEAD that moved meanwhile rebuilds
once. The real index entry of a committed path moves to the new blob only where it held the old HEAD blob.
Known limit: a line two studies changed belongs to the last one to change it."""
import fcntl, glob, json, os, re, stat, subprocess, sys, tempfile, time
from difflib import SequenceMatcher

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECTS = os.path.expanduser("~/.claude/projects")


def git(*a, root=None, inp=None, env=None, check=False):
    r = subprocess.run(["git", "-C", root or ROOT] + list(a), input=inp, capture_output=True,
                       env={**os.environ, **(env or {})})
    if check and r.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(a), r.stderr.decode(errors="replace").strip()))
    return r


def git_dir(root=None):
    return os.path.abspath(os.path.join(root or ROOT, git("rev-parse", "--git-dir", root=root).stdout.decode().strip()))


def store_dir(root=None):
    d = os.path.join(git_dir(root), "fa_owners")
    os.makedirs(d, exist_ok=True)
    return d


def store_path(path, root=None):
    import hashlib
    return os.path.join(store_dir(root), hashlib.sha1(path.encode()).hexdigest() + ".json")


def head_text(path, root=None, rev="HEAD"):
    r = git("show", "%s:%s" % (rev, path), root=root)
    return r.stdout.decode(errors="surrogateescape") if r.returncode == 0 else None


def read_text(p):
    try:
        with open(p, encoding="utf-8", errors="surrogateescape", newline="") as f:   # newline="": CR bytes survive
            return f.read()
    except (FileNotFoundError, NotADirectoryError):      # absent = None; any other error (permissions, I/O) must stop a commit
        return None


def lines(t):
    return (t or "").splitlines(keepends=True)


def opcodes(a, b):
    """difflib opcodes of a -> b, the common prefix and suffix trimmed first (edits are local; results.tex is 24k lines)"""
    n, m = len(a), len(b)
    p = 0
    while p < n and p < m and a[p] == b[p]:
        p += 1
    s = 0
    while s < n - p and s < m - p and a[n - 1 - s] == b[m - 1 - s]:
        s += 1
    ops = [("equal", 0, p, 0, p)] if p else []
    for t, i1, i2, j1, j2 in SequenceMatcher(None, a[p:n - s], b[p:m - s], autojunk=False).get_opcodes():
        ops.append((t, i1 + p, i2 + p, j1 + p, j2 + p))
    if s:
        ops.append(("equal", n - s, n, m - s, m))
    return ops


# ---- the ownership record ----------------------------------------------------------------------------------------

def load(path, root=None):
    try:
        return json.load(open(store_path(path, root)))
    except (OSError, ValueError):
        return None


def advance(st, cur, tag, region):
    """the record carried to the file's current lines `cur`: unchanged lines keep their owner; changed lines get `tag`
    when inside `region` (a set of line indices of cur; None = all), else `?`; then `?` lines and gaps inside the
    region are claimed by `tag` (a racing edit's lines, claimed by its own hook)."""
    snap, own, gap = st["snap"], st["own"], {int(k): v for k, v in st["gap"].items()}
    nown, ngap = [], {}
    inside = (lambda j: True) if region is None else (lambda j: j in region)
    for t, i1, i2, j1, j2 in opcodes(snap, cur):
        if t == "equal":
            nown += own[i1:i2]
            for i in range(i1, i2):
                if i in gap:
                    ngap[j1 + i - i1] = gap[i]
            continue
        nown += [tag if inside(j) else "?" for j in range(j1, j2)]
        if i2 > i1:
            ngap[j1] = tag if (inside(j1) or inside(j1 - 1)) else "?"
    if len(snap) in gap and len(cur) not in ngap:
        ngap[len(cur)] = gap[len(snap)]
    if region is not None:
        for j in region:
            if 0 <= j < len(nown) and nown[j] == "?":
                nown[j] = tag
            if ngap.get(j) == "?":
                ngap[j] = tag
    return {"path": st["path"], "snap": cur, "own": nown, "gap": {str(k): v for k, v in ngap.items()}}


def view(path, cur, root=None):
    """(record over cur, or None when no edit hook recorded the file): changes since the record are `?`"""
    st = load(path, root)
    if st is None:
        return None
    return advance(st, cur, "?", set()) if st["snap"] != cur else st


def record(path, tag, region, root=None, agent_meta=None):
    """the edit hook's update: called after an edit of `path` (relative to the checkout) by `tag`"""
    full = os.path.join(root or ROOT, path)
    cur = lines(read_text(full))
    with open(os.path.join(store_dir(root), "lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if agent_meta and tag not in ("main", "?"):
            ap = os.path.join(store_dir(root), "agents.json")
            try:
                agents = json.load(open(ap))
            except (OSError, ValueError):
                agents = {}
            if agents.get(tag) != agent_meta:
                agents[tag] = agent_meta
                _dump(ap, agents)
        st = load(path, root)
        if st is None:
            base = lines(head_text(path, root))
            st = {"path": path, "snap": base, "own": [None] * len(base), "gap": {}}
        st = advance(st, cur, tag, region)
        h = head_text(path, root)
        if h is not None and lines(h) == cur:
            try:
                os.remove(store_path(path, root))
            except OSError:
                pass
        else:
            _dump(store_path(path, root), st)


def _dump(p, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p))
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, p)


# ---- owners to studies -------------------------------------------------------------------------------------------

def study_names(root=None):
    t = read_text(os.path.join(root or ROOT, "STUDIES.md")) or ""
    return set(re.findall(r"^## ([A-Za-z0-9_]+)", t, re.M))


def subject_study(subject, names):
    """the study a commit subject names: `<study>: ...`, `<study> ...` or `STUDIES <study>: ...`; None otherwise"""
    m = re.match(r"\s*(?:STUDIES\s+)?([A-Za-z0-9_]+)\b", subject or "")
    return m.group(1) if m and m.group(1) in names else None


def meta_file(aid, root=None):
    try:
        p = json.load(open(os.path.join(store_dir(root), "agents.json"))).get(aid)
    except (OSError, ValueError):
        p = None
    if p and os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(PROJECTS, "*", "*", "subagents", "agent-%s.meta.json" % aid))
    return hits[0] if hits else None


def resolve(tag, names, root=None, meta=None, depth=0):
    """an owner tag -> a study name, `main`, `?`, or `agent:<id>` (an agent no study launched)"""
    if tag in (None, "?"):
        return "?"
    if tag == "main":
        return "main"
    p = meta or meta_file(tag, root)
    try:
        d = json.load(open(p)) if p else {}
    except (OSError, ValueError):
        d = {}
    first = re.split(r"[\s:]", (d.get("description") or "").strip())[0]
    if first in names:
        return first
    par = d.get("parentAgentId")
    if par and depth < 8:
        pm = os.path.join(os.path.dirname(p), "agent-%s.meta.json" % par)
        r = resolve(par, names, root, pm if os.path.exists(pm) else None, depth + 1)
        if r not in ("?", "main") and not r.startswith("agent:"):
            return r
    return "agent:%s" % tag


# ---- what a commit of `study` takes from a file ------------------------------------------------------------------

def sections(ls):
    out, name = [["_head", []]], "_head"
    for l in ls:
        m = re.match(r"## ([A-Za-z0-9_]+)", l)
        if m:
            out.append([m.group(1), []])
        out[-1][1].append(l)
    return out


def studies_blob(head, cur, take):
    """STUDIES.md: HEAD with the sections in `take` as they stand in the worktree; (lines, left: other sections changed)"""
    hs, cs = sections(head), sections(cur)
    hd, cd = dict((n, l) for n, l in hs), dict((n, l) for n, l in cs)
    left = sorted(n for n in set(hd) | set(cd) if hd.get(n) != cd.get(n) and n not in take)
    out = [[n, cd[n] if n in take and n in cd else l] for n, l in hs if not (n in take and n not in cd)]
    order = [n for n, _ in cs]
    for k, n in enumerate(order):
        if n in take and n not in hd:
            prev = next((order[j] for j in range(k - 1, -1, -1) if any(o[0] == order[j] for o in out)), None)
            at = next((i + 1 for i, o in enumerate(out) if o[0] == prev), len(out)) if prev else 1
            out.insert(at, [n, cd[n]])
    return [l for _, ls in out for l in ls], left


def blocks(head, cur, rec, names, root=None):
    """[(op, i1, i2, j1, j2, owners)] for each HEAD->cur change, owners resolved per line ('ins' list) and for the block"""
    out = []
    memo = {}
    res = lambda t: memo.setdefault(t, resolve(t, names, root))
    for t, i1, i2, j1, j2 in opcodes(head, cur):
        if t == "equal":
            continue
        per = [res(rec["own"][j]) if j < len(rec["own"]) else "?" for j in range(j1, j2)]
        gaps = {res(v) for k, v in rec["gap"].items() if j1 <= int(k) <= j2} if i2 > i1 else set()
        if i2 > i1 and not gaps:
            gaps = {"?"} if not per else set()
        out.append((t, i1, i2, j1, j2, per, set(per) | gaps))
    return out


UNIT = re.compile(r"\\(paragraph|section|subsection|subsubsection)\b|\\begin\{(figure|table)")


def folders(root):
    """{analysis folder: {studies}} from the `- folder:` lines of STUDIES.md"""
    out, name = {}, None
    for l in lines(read_text(os.path.join(root, "STUDIES.md"))):
        m = re.match(r"## ([A-Za-z0-9_]+)", l)
        name = m.group(1) if m else name
        m = re.match(r"- folder:\s*`?(analysis/[^\s`,]+)", l)
        if m and name:
            out.setdefault(m.group(1).rstrip("/") + "/", set()).add(name)
    return out


def tex_markers(head, cur, i1, i2, j1, j2, fmap, take=()):
    """the studies whose analysis folder the changed block's paragraph or figure names (its includegraphics and `% src:`
    lines; the HEAD side of a deletion too); empty = the block cannot be attributed"""
    a = min(j1, max(len(cur) - 1, 0))
    while a > 0 and not UNIT.search(cur[a]):
        a -= 1
    b = max(j2, j1 + 1)
    while b < len(cur) and not UNIT.search(cur[b]):
        b += 1
    txt = "".join(cur[a:b] + head[i1:i2])
    out = set()
    for f, ss in fmap.items():
        if f in txt:
            out |= (ss & set(take)) or ss      # a folder shared by studies is ambiguous: never excludes the committing one
    return out


def cur_s(t):
    return t or ""


def take_file(path, study, extra, names, root=None, content=None):
    """(new lines or None for a deletion, [left-out descriptions], changed?) for a commit of `study` (+ extra owners)"""
    root = root or ROOT
    h = head_text(path, root)
    c = content if content is not None else read_text(os.path.join(root, path))
    head, cur = lines(h), lines(c)
    take = {study} | set(extra)
    if os.path.basename(path) == "STUDIES.md" and path == "STUDIES.md":
        new, left = studies_blob(head, cur, take)
        return new, ["section %s changed (not yours)" % n for n in left], new != head
    if c is None:
        return None, [], h is not None
    if "\0" in cur_s(c) or "\0" in cur_s(h):        # a binary file has no lines to split: whole, or nothing when recorded to others
        rec = view(path, cur, root)
        oth = (set().union(*[b[6] for b in blocks(head, cur, rec, names, root)]) - take - {"?"}) if rec else set()
        if oth:
            return head, ["binary file recorded to %s" % ", ".join(sorted(oth))], False
        return cur, [], cur != head
    rec = view(path, cur, root)
    tex = path == "docs/results.tex"       # shared by every study: a block is also attributed by what it names
    if rec is None and not tex:
        return cur, [], cur != head
    if rec is None:
        rec = {"own": ["?"] * len(cur), "gap": {}}
    fmap = folders(root) if tex else {}
    bl = blocks(head, cur, rec, names, root)
    owners = set().union(*[b[6] for b in bl]) if bl else set()
    others = owners - take - {"?"}
    ok = take | ({"?"} if not others else set())
    new, left, pos = [], [], 0
    for t, i1, i2, j1, j2, per, own in bl:
        new += head[pos:i1]
        pos = i2
        okb = ok
        if tex:      # `?` lines (no record, a Bash write) go only where the paragraph or figure names this study's folder
            mk = tex_markers(head, cur, i1, i2, j1, j2, fmap, take)
            okb = take | ({"?"} if mk & take and not mk - take else set())
            own = own | {"names " + x for x in mk - take}
        if own <= okb:
            new += cur[j1:j2]
        elif t == "insert":
            new += [cur[j] for j in range(j1, j2) if per[j - j1] in okb]
            left += ["lines %d-%d (%s)" % (j1 + 1, j2, ", ".join(sorted(x.replace("?", "unattributed") for x in own - okb)))]
        else:
            new += head[i1:i2]
            left += ["lines %d-%d (%s)" % (j1 + 1, max(j1 + 1, j2), ", ".join(sorted(x.replace("?", "unattributed") for x in own - okb)))]
    new += head[pos:]
    return new, left, new != head


def foreign(path, study, names, root=None, content=None, caller=None):
    """owners other than `study` (or the caller's own tag) whose uncommitted lines a whole-file commit of `path` would
    carry; [] when none. A fact from the record; no record = []."""
    _, left, _ = take_file(path, study, [caller] if caller else [], names, root, content)
    return left


def owners(path, names, root=None, content=None):
    """the resolved owners of a file's uncommitted changes (STUDIES.md: its changed sections); empty with no record"""
    root = root or ROOT
    head = lines(head_text(path, root))
    cur = lines(content if content is not None else read_text(os.path.join(root, path)))
    if path == "STUDIES.md":
        hd, cd = dict((n, tuple(l)) for n, l in sections(head)), dict((n, tuple(l)) for n, l in sections(cur))
        return {n for n in set(hd) | set(cd) if hd.get(n) != cd.get(n)}
    rec = view(path, cur, root)
    return set().union(*[b[6] for b in blocks(head, cur, rec, names, root)]) if rec else set()


def expand(path, root=None):
    """a named path, or the recorded files and STUDIES.md under a named directory"""
    root = root or ROOT
    if not os.path.isdir(os.path.join(root, path)):
        return [path]
    pre = "" if path in (".", "") else path.rstrip("/") + "/"
    got = [st[0] for st in status(root) if st[0].startswith(pre)]
    changed = git("ls-files", "-z", "-m", "-d", "-o", "--exclude-standard", "--", path, root=root).stdout.decode(
        errors="surrogateescape").split("\0")
    return list(dict.fromkeys(got + [c for c in changed if c] + (["STUDIES.md"] if pre == "" else [])))


def status(root=None):
    root = root or ROOT
    names = study_names(root)
    out = []
    for f in sorted(glob.glob(os.path.join(store_dir(root), "*.json"))):
        if f.endswith("agents.json"):
            continue
        try:
            st = json.load(open(f))
        except (OSError, ValueError):
            continue
        if git("check-ignore", "-q", "--", st["path"], root=root).returncode == 0:
            continue                    # gitignored (and untracked): nothing to commit
        try:
            cur = lines(read_text(os.path.join(root, st["path"])))
        except OSError:
            continue                    # unreadable: no count (a commit of it stops, read_text raises)
        rec = view(st["path"], cur, root)
        cnt = {}
        for b in blocks(lines(head_text(st["path"], root)), cur, rec, names, root):
            for o in b[6]:
                cnt[o] = cnt.get(o, 0) + max(1, b[4] - b[3])
        if cnt:
            out.append((st["path"], cnt, os.path.getmtime(f)))
    return out


# ---- the commit --------------------------------------------------------------------------------------------------

def mode_of(path, root):
    """a regular file's mode from disk (git tracks only the owner's x bit); else HEAD's (a deletion), else 100644"""
    try:
        m = os.lstat(os.path.join(root, path)).st_mode
        if stat.S_ISREG(m):
            return "100755" if m & 0o100 else "100644"
    except OSError:
        pass
    return head_mode(path, root) or "100644"


def head_mode(path, root):
    r = git("ls-tree", "HEAD", "--", path, root=root).stdout.decode().split()
    return r[0] if r else None


def run_hook(name, args, env, root):
    hp = git("config", "core.hooksPath", root=root).stdout.decode().strip() or os.path.join(git_dir(root), "hooks")
    hp = hp if os.path.isabs(hp) else os.path.join(root, hp)
    h = os.path.join(hp, name)
    if not os.access(h, os.X_OK):
        return 0, ""
    r = subprocess.run([h] + args, cwd=root, capture_output=True, text=True, env={**os.environ, **env})
    return r.returncode, r.stdout + r.stderr


def commit(study, extra, msg, paths, root=None, tries=2):
    root = root or ROOT
    names = study_names(root)
    if subject_study(msg.splitlines()[0] if msg else "", names | {"_head"}) != study:
        return 2, "the subject must start with the study's name (%s)" % study
    if any(os.path.normpath(p) in (".", "") for p in paths):
        return 2, "name the paths: a commit of the whole checkout would take every study's untracked files"
    lk = open(os.path.join(store_dir(root), "commit.lock"), "w")
    fcntl.flock(lk, fcntl.LOCK_EX)
    try:
        old = git("rev-parse", "HEAD", root=root, check=True).stdout.decode().strip()
        idx = os.path.join(git_dir(root), "commit_own.%d" % os.getpid())
        env = {"GIT_INDEX_FILE": idx}
        git("read-tree", old, root=root, env=env, check=True)
        report, changed, blobs = [], [], {}
        for p in [e for q in paths for e in expand(q, root)]:
            if os.path.islink(os.path.join(root, p)):
                return 2, "%s is a symlink: commit_own does not take symlinks" % p
            new, left, ch = take_file(p, study, extra, names, root)
            if new is not None and not ch:
                ch = head_mode(p, root) not in (None, mode_of(p, root))     # a mode change alone is a change
            report += ["%s: left out %s" % (p, l) for l in left]
            if not ch:
                continue
            changed.append(p)
            if new is None:
                git("update-index", "--force-remove", "--", p, root=root, env=env, check=True)
                continue
            sha = git("hash-object", "-w", "--stdin", root=root,
                      inp="".join(new).encode("utf-8", errors="surrogateescape"), check=True).stdout.decode().strip()
            blobs[p] = sha
            git("update-index", "--add", "--cacheinfo", "%s,%s,%s" % (mode_of(p, root), sha, p), root=root, env=env,
                check=True)
        if not changed:
            return 1, "\n".join(report + ["nothing of %s to commit in %s" % (study, " ".join(paths))])
        others = sorted(set(extra) - {study})
        full = msg + ("\n\nStudies: %s\n" % ", ".join(others) if others else "\n")
        rc, out = run_hook("pre-commit", [], env, root)
        if rc:
            return rc, out + "\ncommit_own: the pre-commit hook refused; nothing committed"
        mf = idx + ".msg"
        open(mf, "w").write(full)
        rc, out2 = run_hook("commit-msg", [mf], env, root)
        if rc:
            return rc, out2 + "\ncommit_own: the commit-msg hook refused; nothing committed"
        full = open(mf).read()
        tree = git("write-tree", root=root, env=env, check=True).stdout.decode().strip()
        new = git("commit-tree", tree, "-p", old, root=root, inp=full.encode(), check=True).stdout.decode().strip()
        r = git("update-ref", "-m", "commit_own: " + msg.splitlines()[0], "HEAD", new, old, root=root)
        if r.returncode:
            if tries > 1 and git("rev-parse", "HEAD", root=root).stdout.decode().strip() != old:
                lk.close()
                return commit(study, extra, msg, paths, root, tries - 1)
            return 1, "commit_own: the ref update failed: %s" % r.stderr.decode().strip()
        for p in changed:          # the real index follows only where it held the old HEAD blob
            cur_e = git("ls-files", "-s", "--", p, root=root).stdout.decode().split()
            old_b = git("rev-parse", "-q", "--verify", "%s:%s" % (old, p), root=root).stdout.decode().strip()
            if (cur_e[1] if cur_e else "") != old_b:
                continue
            for _ in range(20):
                if p in blobs:
                    r = git("update-index", "--add", "--cacheinfo", "%s,%s,%s" % (mode_of(p, root), blobs[p], p),
                            root=root)      # --add: a new file is absent from the index, else it shows as a staged deletion
                else:
                    r = git("update-index", "--force-remove", "--", p, root=root)
                if r.returncode == 0 or b"index.lock" not in r.stderr:
                    break
                time.sleep(0.5)
        git("gc", "--auto", root=root)
        return 0, "\n".join(["[%s] %s" % (new[:9], msg.splitlines()[0])] + report)
    finally:
        for f in (os.path.join(git_dir(root), "commit_own.%d" % os.getpid()),
                  os.path.join(git_dir(root), "commit_own.%d.msg" % os.getpid())):
            try:
                os.remove(f)
            except OSError:
                pass
        lk.close()


def main(argv):
    if argv[:1] == ["--status"]:
        for p, cnt, t in status():
            print("%s: %s (record %s)" % (p, ", ".join("%s %d" % kv for kv in sorted(cnt.items())),
                                        time.strftime("%Y-%m-%d %H:%M", time.localtime(t))))
        return 0
    if "--" not in argv or "-m" not in argv or not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    paths = argv[argv.index("--") + 1:]
    opts = argv[1:argv.index("--")]
    extra, msg, i = [], None, 0
    while i < len(opts):
        if opts[i] == "--with":
            extra.append(opts[i + 1])
            i += 2
        elif opts[i] == "-m":
            msg = opts[i + 1]
            i += 2
        else:
            print("unknown option %s" % opts[i])
            return 2
    rel = [os.path.relpath(os.path.abspath(p), ROOT) for p in paths]
    rc, out = commit(argv[0], extra, msg, rel)
    print(out)
    if rc == 0 and "STUDIES.md" in rel:
        for study in [argv[0]] + extra:
            settled_note(study, out[1:out.index("]")])
    return rc


def settled_note(study, sha):
    """A note, never a refusal (agent_redesign [62]): the section just committed reopens its study on a setting Joaquin has
    decided (config/decided.yaml) and does not name the decision."""
    try:
        import decided
        old, new = ("".join(dict(sections(lines(head_text("STUDIES.md", rev=r)))).get(study, [])) for r in (sha + "~1", sha))
        for r in decided.reopened(old, new):
            print("NOTE %s is reopened and names %s, which Joaquin settled for every study in %s (`site decisions "
                  "--project FA`, his words). Drop what it settles; what stays names %s in the section." % (
                      study, r["key"], r["decision"], r["decision"]))
    except Exception as e:      # noqa: BLE001
        print("commit_own: the section was not checked against config/decided.yaml: %r" % (e,))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
