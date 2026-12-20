"""verify_claims on a `% src` line that carries no `% claim` (kit_benchmark worker's suspicion, 2026-12-20): the src is
checked for existence at its @commit but never run; every number the change adds still needs a claim, so nothing
stated goes unchecked."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VC = os.path.join(ROOT, "tools", "verify_claims.py")
SCRIPT = "import json, pathlib\npathlib.Path(%r).write_text('ran')\nprint(json.dumps({'x': 0.42}))\n"


def repo(tmp_path):
    r = tmp_path / "r"
    (r / "tools").mkdir(parents=True)
    (r / "docs").mkdir()
    marker = tmp_path / "ran"
    (r / "tools" / "probe.py").write_text(SCRIPT % str(marker))
    (r / "docs" / "results.tex").write_text("\\section{A}\nOld text.\n")
    g = lambda *a: subprocess.run(["git", "-C", str(r)] + list(a), check=True, capture_output=True, text=True)
    g("init", "-q")
    g("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    g("-c", "user.email=t@t", "-c", "user.name=t", "-c", "core.hooksPath=/dev/null", "commit", "-qm", "base")
    sha = g("rev-parse", "--short", "HEAD").stdout.strip()
    return r, marker, sha


def check(r, para):
    p = r / "docs" / "results.tex"
    p.write_text(p.read_text() + "\n" + para + "\n")
    return subprocess.run([sys.executable, VC, "--root", str(r), "--worktree"], capture_output=True, text=True)


def test_src_without_claims_or_numbers_passes_unrun(tmp_path):
    r, marker, sha = repo(tmp_path)
    out = check(r, "%% src: python3 tools/probe.py @%s\nThe figure shows the trend." % sha)
    assert out.returncode == 0, out.stdout + out.stderr
    assert not marker.exists()          # the suspicion holds: the src is never run


def test_src_without_claims_but_a_number_fails(tmp_path):
    r, marker, sha = repo(tmp_path)
    out = check(r, "%% src: python3 tools/probe.py @%s\nThe error is 0.42." % sha)
    assert out.returncode == 1 and "0.42 is no claim's value" in out.stdout, out.stdout
    assert not marker.exists()


def test_src_with_a_claim_is_run(tmp_path):
    r, marker, sha = repo(tmp_path)
    out = check(r, "%% src: python3 tools/probe.py @%s\n%% claim: x=0.42\nThe error is 0.42." % sha)
    assert out.returncode == 0, out.stdout + out.stderr
    assert marker.exists()


def test_src_missing_script_without_claims_fails(tmp_path):
    r, marker, sha = repo(tmp_path)
    out = check(r, "%% src: python3 tools/nothere.py @%s\nThe figure shows the trend." % sha)
    assert out.returncode == 1, out.stdout
