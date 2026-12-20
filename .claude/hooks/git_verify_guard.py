#!/usr/bin/env python3
"""PreToolUse convenience (setup redesign, D121): catches, at the command, the usual ways of skipping the claims check
of .githooks (pre-commit, pre-merge-commit), so a problem is seen before it is committed. It is not the gate and can
be got around (a script, an alias); the gate is a check of state: plan_check.py and auto_push.sh run
tools/verify_claims.py over every trunk commit since the last verified one (`plan claims`). Refused here:
  - git commit -n / --no-verify, git merge --no-verify;
  - git -c core.hooksPath=..., --config-env for it, git config of core.hooksPath (set, unset, any scope), any GIT_CONFIG_*
    variable (they inject config), and Edit/Write of .git/config or .git/hooks; a Bash write into either (a redirect,
    a writing program, sed -i, after a cd into .git included); a GIT_CONFIG* or .git/config|hooks named only by a
    search, a `for` word list, `site ...`, a git read or a Python script's argument is data and passes;
  - git stash with -u / --include-untracked / -a / --all in the shared checkout;
  - git pull (fetch, then merge: the merge is checked);
  - the same inside sh -c, bash -c, eval or a heredoc fed to a shell;
  - git merge <ref> and git cherry-pick <commit> whose incoming change to docs/results.tex fails
    tools/verify_claims.py (a fast-forward merge runs no hook, so the range is checked here, ff or not);
  - a git commit whose -m message attributes the work to an assistant (tools/attribution.py; B7).
The command is read through cmdparse.py (shared by the Bash guards): heredoc bodies fed to python, cat, git ... are
data and quoted strings are values, so a body or a message that only names these forms is not refused. A command that
cannot be parsed is refused only when a risky form appears outside quotes and heredocs.
A merge's range check gets CHECK_S seconds; past that the merge is let through (the state check catches it later).
core.hooksPath was set once by the D121 switch-over (tools/retired/switch_over.sh), before this guard existed. The
merge's review check (unreviewed_merge, tools/review_state.py) went with the review backlogs (design C9, H12): a
study's "code reviewed <commit>" line is the check now."""
import json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmdparse  # noqa: E402

WRAPPERS = {"command", "env", "sudo", "nice", "time", "nohup", "exec", "then", "do", "else", "elif", "if", "while",
            "until", "!", "{", "xargs"}
# for a command cmdparse cannot parse (an unbalanced quote outside any heredoc, $'...'): refused only when one of the
# risky forms appears in its code, outside heredoc bodies and quoted strings (scan_text); a heredoc with an apostrophe
# before an ordinary git add/commit parses once its body is taken out
RISKY = re.compile(r"core\.hookspath|--no-ve|\bGIT_CONFIG|\bcommit\b[^;&|\n]*\s-(?!-)[A-Za-z]*n|"
                   r"\bgit\b[^;&|\n]*\s(?:pull|merge|cherry-pick)\b", re.I)
RISKY_C = re.compile(r"\bgit\b[^;&|\n]*\s-c\s*['\"]?core\.", re.I)      # on the code with its quotes kept
READ_OPTS = {"--get", "--get-all", "--show-origin", "--show-scope", "--local", "--global", "--system", "--worktree"}
GLOBAL_ARG = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--exec-path"}
COMMIT_ARG = set("mFCct")                      # git commit short options that take a value
CHECK_S = 90             # seconds for the claims check of a merge's range; registered with a 120 s hook timeout


def run_segments(cmd):
    """Every simple command bash would run (cmdparse.all_segments: sh -c / bash -lc / eval inner commands and command
    substitutions included), with redirections (2>&1, > f, < f) dropped; None when the text cannot be parsed."""
    segs = cmdparse.all_segments(cmd)
    if segs is None:
        return None
    out = [k for k in (cmdparse.strip_redirs(seg) for seg in segs) if k]
    return out


def no_verify(tok):
    return tok.startswith("--no-ve") and "--no-verify".startswith(tok.split("=")[0])


def git_call(seg):
    """(-C dir or None, [-c k=v...], subcommand, its args) when the segment runs git, else None."""
    i = 0
    while i < len(seg) and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", seg[i]) or os.path.basename(seg[i]) in WRAPPERS):
        i += 1
    if i >= len(seg) or os.path.basename(seg[i]) != "git":
        return None
    i, cdir, confs = i + 1, None, []
    while i < len(seg) and seg[i].startswith("-"):
        t = seg[i]
        name = t.split("=")[0]
        val = t.split("=", 1)[1] if "=" in t and name in GLOBAL_ARG else None
        if name in GLOBAL_ARG and val is None:
            i += 1
            val = seg[i] if i < len(seg) else ""
        if name == "-C":
            cdir = os.path.join(cdir or "", val)
        elif name in ("-c", "--config-env"):
            confs.append(val)
        i += 1
    return (cdir, confs, seg[i] if i < len(seg) else "", seg[i + 1:])


def commit_skips(args):
    skip = False
    for t in args:
        if skip:
            skip = False
            continue
        if t == "--":
            break
        if no_verify(t):
            return True
        if t.startswith("-") and not t.startswith("--") and len(t) > 1:
            for j, ch in enumerate(t[1:]):
                if ch == "n":
                    return True
                if ch in COMMIT_ARG:
                    skip = j == len(t) - 2          # the value is the next token
                    break
        elif t in ("--message", "--file", "--reuse-message", "--reedit-message", "--template", "--author", "--date",
                   "--cleanup", "--fixup", "--squash", "--trailer", "--pathspec-from-file"):
            skip = True
    return False


def stash_untracked(args):
    """git stash [push|save] with -u / --include-untracked / -a / --all (short flags may be clustered), before any --; with a pathspec after -- it is limited to those paths, so not refused."""
    if "--" in args and args[args.index("--") + 1:]:  # a pathspec limits the stash to the named paths
        return False
    for t in args:
        if t == "--":
            break
        if t in ("--include-untracked", "--all") or (re.match(r"^-[A-Za-z]+$", t) and set(t[1:]) & set("ua")):
            return True
    return False


def shared_checkout(repo):
    """repo's worktree is the checkout these hooks live in (~/work/FA), not a worktree under worktrees/."""
    top = git(repo, "rev-parse", "--show-toplevel").stdout.strip()
    return bool(top) and os.path.realpath(top) == os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def refs(args, with_value=("-m", "-s", "-X", "--strategy", "--strategy-option", "-F", "--file", "--into-name")):
    out, skip = [], False
    for t in args:
        if skip:
            skip = False
        elif t in with_value:
            skip = True
        elif not t.startswith("-"):
            out.append(t)
    return out


def attributed(repo, args):
    """a `git commit -m/--message` whose message attributes the work to an assistant (tools/attribution.py, the
    pattern .githooks/commit-msg applies to every commit)."""
    msgs, k = [], 0
    while k < len(args):
        t = args[k]
        if (t in ("-m", "--message") or re.match(r"^-[A-Za-z]*m$", t)) and k + 1 < len(args):
            msgs.append(args[k + 1])
            k += 2
            continue
        if t.startswith("--message="):
            msgs.append(t.split("=", 1)[1])
        elif t.startswith("-m") and len(t) > 2 and not t.startswith("--"):
            msgs.append(t[2:])
        k += 1
    if not msgs:
        return None
    top = git(repo, "rev-parse", "--show-toplevel").stdout.strip() or repo
    sys.path.insert(0, os.path.join(top, "tools"))
    try:
        import attribution
    except ImportError:
        return None
    bad = attribution.offending("\n\n".join(msgs))
    return ("a commit message attributing the work to an assistant (~/work/CLAUDE.md, What you may do: no attribution): %s" % "; ".join(bad)) if bad else None


def heredoc_attributed(cmd, cwd):
    """a commit message given as a heredoc (`git commit -F - <<'EOF'`) that attributes the work to an assistant."""
    _, bodies = cmdparse.heredocs(cmd)
    for line, body in bodies:
        if cmdparse.feeder(line) == "git" and re.search(r"\bcommit\b", line):
            why = attributed(cwd, ["-m", body])
            if why:
                return why
    return None


def reads_hookspath(sub, args):
    """`git config [--get|--show-origin|scope...] core.hooksPath` or `git config get core.hooksPath`: a read."""
    a = [x.lower() for x in args]
    if a[:1] == ["get"]:
        a = a[1:]
    return sub == "config" and [x for x in a if x not in READ_OPTS] == ["core.hookspath"]


def check_range(repo, rng):
    v = os.path.join(repo, "tools", "verify_claims.py")
    if not os.path.exists(v):
        return None
    try:
        r = subprocess.run([sys.executable, v, "--root", repo, "--rev", rng], capture_output=True, text=True,
                           timeout=CHECK_S)
    except subprocess.TimeoutExpired:
        sys.stderr.write("git verify guard: the claims check of %s took over %d s; let through (plan_check checks "
                         "trunk afterwards)\n" % (rng, CHECK_S))
        return None
    return None if r.returncode == 0 else (r.stdout + r.stderr).strip()[-1500:]


def git(repo, *a):
    return subprocess.run(["git", "-C", repo] + list(a), capture_output=True, text=True)


MENTION = re.compile(r"\bGIT_CONFIG\w*|\.git/(?:config|hooks)\b")
# a segment whose words are data when they name GIT_CONFIG* or .git/config|hooks (agent_redesign step 42: 8 of the 10
# refusals of 2026-11-26..12-14 were a grep, a `for` list of strings or a text argument of plan.py / site ack)
SEARCHERS = {"grep", "egrep", "fgrep", "rg", "cat", "head", "tail", "less", "wc", "diff", "ls", "stat", "file",
             "md5sum", "sha256sum", "cut", "sort", "uniq", "jq", "site", "for"}
# a program that, downstream of a mention in its own pipeline (or loop, group, substitution), can write or run what it
# reads: a writer, xargs, a shell, eval/source, read (a while-read loop), sed -i, an interpreter or awk (repo-reviewer
# a64aac10 on 7e612c96f); prog() drops xargs as a wrapper, so xargs is also looked for among the raw words
FLOW_PROGS = {"rm", "mv", "cp", "ln", "tee", "dd", "truncate", "install", "chmod", "touch", "rsync", "xargs", "sh",
              "bash", "zsh", "dash", "eval", "source", ".", "read", "awk", "gawk", "perl", "ruby", "node"}
GIT_READS = {"log", "show", "grep", "diff", "blame"}
RC_FILE = re.compile(r"(?:^|/)\.(?:bash_profile|bash_login|bashrc|profile|zshrc|zshenv|zprofile|envrc)$")
GIT_PATH = re.compile(r"(?:^|/)\.git/(?:config$|hooks(?:/|$))")
WRITERS = {"tee", "cp", "mv", "rm", "ln", "install", "chmod", "truncate", "touch", "dd", "rsync", "shred", "unlink"}
# a mention goes to mention_is_code when the code holds a redirect, sed -i or a program of WRITERS, FLOW_PROGS or an
# interpreter: one list, so a program added to a set is read here too (repo-reviewer ada78ac2 on d50c68484)
SENDS = re.compile(r">|\bsed\b.*-i|(?<![\w.-])(?:%s|python[0-9.]*|perl|ruby|node)(?![\w-])" % "|".join(
    sorted(map(re.escape, WRITERS | FLOW_PROGS), key=len, reverse=True)))


def _redirect_targets(seg):
    out = []
    for i, t in enumerate(seg):
        if re.match(r"^[0-9]*&?>>?\|?$", t) and i + 1 < len(seg):
            out.append(seg[i + 1])
        elif re.match(r"^[0-9]*&?>>?[^>&|]", t) and not re.match(r"^[0-9]*>&[0-9-]+$", t):
            out.append(re.sub(r"^[0-9]*&?>>?", "", t))
    return out


def _data_segment(seg):
    """The segment only reads or carries the text: a search, a `for` word list, `site ...`, a git read, or a Python
    script file given it as an argument (never python -c / -, whose strings are code), with no output into a shell
    rc file."""
    ws = cmdparse.words(seg)
    p = cmdparse.prog(ws)
    if any(RC_FILE.search(t) for t in _redirect_targets(seg)):
        return False
    if p in SEARCHERS:
        return True
    if p == "git":
        g = git_call(seg)
        return bool(g) and g[2] in GIT_READS
    if cmdparse.INTERP.match(p):
        first = next((w for w in ws[1:] if not w.startswith("-")), "")
        return first.endswith(".py") and not any(re.fullmatch(r"-[a-zA-Z]*c", w) for w in ws[1:ws.index(first)])
    return False


def mention_is_code(cmd):
    """GIT_CONFIG* or .git/config|hooks in the code (data heredocs out, quotes kept: env "GIT_CONFIG_COUNT=1" git ...
    injects too) outside a data segment, or in a data segment whose output can reach a FLOW_PROGS program: one in the
    same pipeline (the whole ;/&&/||-free stretch, loops, groups and substitutions included), or one in a later stretch
    that names a file this stretch writes; an unparsable command or one with a heredoc and a mention counts as code."""
    code = cmdparse.code_text(cmd)
    if not MENTION.search(code):
        return False
    segs = cmdparse.all_segments(cmd)
    items = _pipelines(code)
    if segs is None or items is None or cmdparse.HEREDOC.search(cmd):
        return True                  # shortcut: a heredoc's substitution lines lose their pipe, so any heredoc is code
    if any(MENTION.search(x) for x in cmdparse.substitutions(code)) and any(map(_flows, segs)):
        return True                  # a substitution's output goes wherever its value goes (x=$(ls ...); rm $x)
    for item in items:
        for seg in item:
            if not any(MENTION.search(t) for t in seg):
                continue
            if not (_data_segment(seg) and _loop_var_read_only(seg, segs)) or \
                    any(_flows(s) for s in item if s is not seg):
                return True
            # shortcut: a file reached through another name (a variable, a glob) is not followed
            out = {t for s2 in item for t in _redirect_targets(s2) if t != "/dev/null" and not t.startswith("&")}
            if any(o in t for it in items if it is not item and any(map(_flows, it)) for s2 in it for t in s2
                   for o in out):
                return True          # written to a file that a later writer or shell reads
    return False


def _flows(seg):
    ws = cmdparse.words(cmdparse.strip_redirs(seg))
    p = cmdparse.prog(ws)
    return (p in FLOW_PROGS | WRITERS or bool(cmdparse.INTERP.match(p)) or any(os.path.basename(t) == "xargs" for t in seg)
            or (p == "sed" and any(w.startswith("-i") or w == "--in-place" for w in ws)))


OPEN, CLOSE = {"for", "while", "until", "if", "case", "{", "select"}, {"done", "fi", "esac", "}"}


def _pipelines(code):
    """The code split into its top-level stretches (cut at ; && || & and newlines outside parentheses, loops, ifs and
    braces), each a list of the segments in it; None when it cannot be parsed."""
    import shlex
    try:
        lx = shlex.shlex(cmdparse.strip_comments(code), posix=True, punctuation_chars=";&|<>()\n")
        lx.whitespace, lx.commenters, lx.whitespace_split = " \t\r", "", True
        toks = list(lx)
    except ValueError:
        return None
    items, item, seg, depth = [], [], [], 0
    for t in toks + [";"]:
        punct = bool(t) and set(t) <= cmdparse.SEP | set("<>")
        if punct:
            depth += t.count("(") - t.count(")")
        if not punct or (set(t) & set("<>") and "(" not in t):
            seg.append(t)
            continue                 # a redirect stays in its segment; <( and >( open a new one
        if seg:
            lead = [w for w in seg if w not in ("do", "then", "else", "elif", "!", "time")]
            depth += (lead[0] in OPEN if lead else 0) - (seg[0] in CLOSE)
            item.append(seg)
        seg = []
        cut = ";" in t or "&&" in t or "||" in t or re.search(r"(?<![|&])&(?!&)", t) or ("\n" in t and "|" not in t)
        if depth <= 0 and cut:
            if item:
                items.append(item)
            item, depth = [], 0
    return items


def _loop_var_read_only(seg, segs):
    """A `for VAR in <words>` header is data only while every segment that expands $VAR only searches, reads (git log) or prints
    it (no redirect): `for f in .git/hooks/*; do rm "$f"; done` and `for v in GIT_CONFIG_...=x; do export "$v"; done`
    are code (repo-reviewer, step 42)."""
    ws = cmdparse.words(seg)
    if cmdparse.prog(ws) != "for" or len(ws) < 2:
        return True
    use = re.compile(r"\$(?:\{%s\b|%s\b)" % (re.escape(ws[1]), re.escape(ws[1])))
    for other in segs:
        if other is seg or not any(use.search(t) for t in other):
            continue
        p = cmdparse.prog(cmdparse.words(other))
        if p == "for" or not (_data_segment(other) or p in ("echo", "printf")) or _redirect_targets(other):
            return False
    return True


def git_path_write(cmd):
    """The .git/config or .git/hooks path a command writes (a redirect target, an argument of a writing program or
    sed -i), a bare target after a `cd` into .git or .git/hooks included; None when it writes none."""
    segs = cmdparse.all_segments(cmd)
    here = ""
    for seg in segs or []:
        words = cmdparse.words(seg)
        prog = cmdparse.prog(words)
        if prog in ("cd", "pushd"):
            d = words[1] if len(words) > 1 else ""
            here = d.rstrip("/") + "/" if re.search(r"(?:^|/)\.git(?:/hooks)?/?$", d) else \
                (here + d.rstrip("/") + "/" if here and not d.startswith("/") and d not in ("", "-", "..") else "")
            continue
        at = lambda t: t if t.startswith("/") or not here else here + t
        for t in _redirect_targets(seg):
            if GIT_PATH.search(at(t)):
                return at(t)
        hit = next((at(t) for t in words[1:] if GIT_PATH.search(at(t))), None)
        finds = prog == "find" and ("-delete" in words or any(
            w in ("-exec", "-execdir", "-ok", "-okdir") and j + 1 < len(words) and os.path.basename(words[j + 1]) in
            WRITERS | FLOW_PROGS for j, w in enumerate(words)))             # find -delete, find -exec rm (repo-reviewer)
        if hit and (prog in WRITERS or finds or
                    (prog == "sed" and any(w.startswith("-i") or w == "--in-place" for w in words))):
            return hit
    return None


def refusal(cmd, cwd, depth=0):
    code, scan = cmdparse.code_text(cmd), cmdparse.scan_text(cmd)
    if re.search(r"\bGIT_CONFIG\w*", code) and mention_is_code(cmd):
        return "a GIT_CONFIG_* variable (it injects git config, core.hooksPath included)"
    hp = re.search(r"core\.hookspath", scan, re.I)
    if not hp and "git" not in code:
        return None
    segs = run_segments(cmd)                  # all_segments takes the heredocs out itself
    if segs is None:
        m = RISKY.search(scan) or RISKY_C.search(code)
        return "a command that cannot be parsed, with %r outside quotes and heredocs (run it on its own)" % (
            m.group(0)[:40]) if m else None
    for seg in segs if hp else ():
        if any(re.search(r"core\.hookspath", t, re.I) for t in seg):
            g = git_call(seg)
            words = [t for t in seg if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t)]
            shell = bool(words) and os.path.basename(words[0]) in ("sh", "bash", "zsh", "dash", "eval")
            if not shell and not (g and not g[1] and reads_hookspath(g[2], g[3])):
                return ("core.hooksPath named in a command (only reading it, `git config core.hooksPath`, "
                        "is allowed)")
    for seg in segs:
        words = [t for t in seg if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t)]
        prog = os.path.basename(words[0]) if words else ""
        inner = (cmdparse.inner_commands(seg) or [None])[0]
        if inner is not None:
            why = refusal(inner, cwd, depth + 1) if depth < 4 else "nested shells"
            if why:
                return why
            continue
        g = git_call(seg)
        if not g:
            continue
        cdir, confs, sub, args = g
        repo = os.path.join(cwd, cdir) if cdir else cwd
        if any(c.split("=")[0].lower() in ("core.hookspath",) for c in confs):
            return "git -c core.hooksPath (it skips the claims hooks)"
        if sub == "config" and not reads_hookspath(sub, args) and any(a.lower().split("=")[0] == "core.hookspath" for a in args):
            return "git config core.hooksPath (set once by the D121 switch-over)"
        if sub == "commit" and commit_skips(args):
            return "git commit -n / --no-verify (it skips the claims check)"
        if sub == "commit":
            why = attributed(repo, args)
            if why:
                return why
        if sub == "merge" and any(no_verify(a) for a in args):
            return "git merge --no-verify"
        if sub == "stash" and stash_untracked(args) and shared_checkout(repo):
            return ("git stash -u unlinks every agent's untracked files in this shared checkout, including outputs "
                    "detached jobs are writing; commit or name your own paths instead.")
        if sub == "pull":
            return "git pull (git fetch, then git merge, so the incoming change is checked)"
        if sub == "merge" and not any(a in ("--abort", "--continue", "--quit") for a in args):
            for ref in refs(args):
                base = git(repo, "merge-base", "HEAD", ref).stdout.strip()
                if base:
                    why = check_range(repo, "%s..%s" % (base, ref))
                    if why:
                        return "merging %s brings numbers the claims check refuses:\n%s" % (ref, why)
        if sub == "cherry-pick" and not any(a in ("--abort", "--continue", "--quit", "--skip") for a in args):
            for ref in refs(args, with_value=("-m", "--mainline", "-X", "--strategy", "--strategy-option")):
                if ".." in ref:
                    return "cherry-pick of a range (pick commits one by one, each is checked)"
                why = check_range(repo, "%s^..%s" % (ref, ref))
                if why:
                    return "cherry-picking %s brings numbers the claims check refuses:\n%s" % (ref, why)
    return None


# ---- commit ownership and history (agent_redesign 2026-12-20, tools/commit_own.py) -------------------------------
REWRITE = {"commit-tree", "update-ref", "symbolic-ref", "rebase", "filter-branch", "filter-repo", "replace"}
COMMIT_VAL = {"-m", "--message", "-F", "--file", "-C", "--reuse-message", "-c", "--reedit-message", "-t",
              "--template", "--author", "--date", "--cleanup", "--fixup", "--squash", "--trailer"}


def _co(top):
    sys.path.insert(0, os.path.join(top, "tools"))
    import commit_own
    return commit_own


def _caller(co, inp, names, top):
    aid, sess, tp = inp.get("agent_id"), inp.get("session_id"), inp.get("transcript_path")
    if not aid:
        return "main", "main"
    meta = os.path.join(os.path.dirname(tp), sess, "subagents", "agent-%s.meta.json" % aid) if sess and tp else None
    return aid, co.resolve(aid, names, top, meta if meta and os.path.exists(meta) else None)


def _commit_parts(args):
    """(subject or None, paths, mode): mode 'paths' (-- or bare pathspecs), 'all' (-a) or 'index'"""
    subject, paths, skip, alls = None, [], None, False
    for k, t in enumerate(args):
        if skip:
            if skip in ("-m", "--message") and subject is None:
                subject = t.splitlines()[0] if t else ""
            skip = None
            continue
        if t == "--":
            paths += args[k + 1:]
            break
        if t.startswith("--message="):
            subject = subject or t.split("=", 1)[1].splitlines()[0]
        elif t in COMMIT_VAL:
            skip = t
        elif re.match(r"^-[A-Za-z]+$", t):
            alls = alls or "a" in t[1:].split("m")[0]
            if t.endswith("m"):
                skip = "-m"
        elif t == "--all":
            alls = True
        elif not t.startswith("-"):
            paths.append(t)
    return subject, paths, "paths" if paths else ("all" if alls else "index")


def ownership(segs, cwd, inp):
    """refusal text or None: a commit carrying another owner's lines, a commit as another study, a discard of another
    owner's uncommitted lines, a history-rewrite permission in a subagent's command."""
    aid = inp.get("agent_id")
    for seg in segs:
        words = [t for t in seg if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t)]
        lead = []                    # the assignments bash makes for the command (before it, or after `env`)
        for t in seg:
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
                lead.append(t)
            elif os.path.basename(t) not in ("env", "export", "command", "nohup", "nice", "time"):
                break
        if aid and any(t.startswith("FA_HISTORY_REWRITE=") for t in lead):
            return ("FA_HISTORY_REWRITE in an agent's command: no agent rewrites trunk's history (a guard that "
                    "refuses wrongly is fixed with a replay test, never routed around)")
        g = git_call(seg)
        co_call = None if g else next((k for k, t in enumerate(words[:3]) if t.endswith("tools/commit_own.py")), None)
        if not g and co_call is None:
            continue
        repo = os.path.join(cwd, g[0]) if g and g[0] else cwd
        top = git(repo, "rev-parse", "--show-toplevel").stdout.strip()
        if not top or not os.path.exists(os.path.join(top, "tools", "commit_own.py")):
            continue
        co = _co(top)
        names = co.study_names(top)
        tag, me = _caller(co, inp, names, top)
        if co_call is not None:
            s = words[co_call + 1] if co_call + 1 < len(words) else ""
            if aid and me in names and s in names and s != me:
                return "tools/commit_own.py %s run by a worker of %s: an agent commits only its own study" % (s, me)
            continue
        sub, args = g[2], g[3]
        if sub in REWRITE and aid:
            return ("git %s: no agent rewrites commits (trunk only moves forward; .githooks/reference-transaction "
                    "refuses it too). A guard that refused your commit wrongly is reported and fixed, never routed "
                    "around" % sub)
        if sub == "commit":
            if "--amend" in args and aid:
                return "git commit --amend: no agent rewrites commits (a wrong refusal is reported, never routed around)"
            subject, paths, mode = _commit_parts(args)
            study = co.subject_study(subject, names)
            if aid and me in names and study and study != me:
                return "a commit subject naming %s by a worker of %s: an agent commits only its own study" % (study, me)
            if mode == "all":
                paths = git(top, "diff", "--name-only").stdout.split()
            elif mode == "index":
                paths = git(top, "diff", "--cached", "--name-only").stdout.split()
            own = study or (me if me in names else None)
            bad = []
            for p in paths:
                rel = os.path.relpath(os.path.join(repo, p), top)
                content = git(top, "show", ":" + rel).stdout if mode == "index" else None
                if own is None:      # no study named: refused only when two or more owners' lines ride together
                    ow = co.owners(rel, names, top, content) - {"?"}
                    left = ["has lines of %s" % ", ".join(sorted(ow))] if len(ow) >= 2 else []
                else:
                    left = co.foreign(rel, own, names, top, content,
                                      caller=me if me.startswith("agent:") or me == "main" else None)
                bad += ["%s %s" % (rel, l) for l in left]
            if bad:
                w = " ".join("--with %s" % x for x in ([me] if me.startswith("agent:") else []))
                return ("this commit would carry lines another study or agent wrote: %s. Commit only yours: python3 "
                        "tools/commit_own.py %s %s-m \"<subject>\" -- %s (it leaves the others' lines in the worktree)"
                        % ("; ".join(bad[:6]), own or "<study>", w + " " if w else "",
                           " ".join(os.path.relpath(os.path.join(repo, p), top) for p in paths)))
        discard = ((sub == "checkout" and ("--" in args or any(os.path.isfile(os.path.join(repo, a)) for a in args
                                                                 if not a.startswith("-"))))
                   or (sub == "restore" and not (("--staged" in args or "-S" in args) and "--worktree" not in args
                                                 and "-W" not in args))
                   or (sub == "reset" and "--hard" in args) or sub == "clean"
                   or (sub == "stash" and (not args or args[0] in ("push", "save") or args[0].startswith("-"))))
        if discard and shared_checkout(repo):
            named = [a for a in (args[args.index("--") + 1:] if "--" in args else
                                 [a for a in args if not a.startswith("-") and os.path.exists(os.path.join(repo, a))])]
            if sub in ("reset", "clean", "stash") and not ("--" in args and named):
                named = [st[0] for st in co.status(top)] + ["STUDIES.md"]
            hit = []
            for p in named:
                for rel in co.expand(os.path.relpath(os.path.join(repo, p), top), top):
                    ow = co.owners(rel, names, top) - {"?", me, "_head"}
                    if ow:
                        hit.append("%s: lines of %s" % (rel, ", ".join(sorted(ow))))
            if hit:
                return ("git %s would discard uncommitted lines other studies or agents wrote (%s); restore only "
                        "your own lines with Edit" % (sub, " | ".join(hit[:4])))
    return None


def main():
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    tool, ti = inp.get("tool_name", ""), inp.get("tool_input") or {}
    why = None
    if tool in ("Edit", "Write", "MultiEdit"):
        p = (ti.get("file_path") or "").replace(os.sep, "/")
        if re.search(r"(?:^|/)\.git/(?:config$|hooks/)", p):
            why = "%s of %s" % (tool, p)
    elif tool == "Bash":
        cmd = ti.get("command") or ""
        code = cmdparse.code_text(cmd)         # a heredoc body that only names .git/hooks writes nothing there
        w = git_path_write(cmd)
        if w:
            why = "a write to %s" % w
        elif re.search(r"\.git/(?:config\b|hooks/)", code) and SENDS.search(code) and mention_is_code(cmd):
            # the old text match, now only outside data segments, over the same program sets as the exact checks
            why = "a write to .git/config or .git/hooks"
        else:
            why = refusal(cmd, inp.get("cwd") or os.getcwd()) or heredoc_attributed(cmd, inp.get("cwd") or os.getcwd())
            if not why and re.search(r"\bgit\b|commit_own|FA_HISTORY_REWRITE", cmd):
                try:
                    segs = run_segments(cmd)
                    why = ownership(segs, inp.get("cwd") or os.getcwd(), inp) if segs else None
                except Exception as e:      # an error of the ownership check never blocks
                    sys.stderr.write("git verify guard: ownership check skipped (%s)\n" % e)
    if why:
        sys.stderr.write("git verify guard: refused (%s).\n" % why)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
