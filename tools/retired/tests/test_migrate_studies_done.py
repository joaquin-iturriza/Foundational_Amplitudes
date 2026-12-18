"""tools/migrate_studies.py --done and --earlier (design H6, H7), on the frozen plan/plan.yaml and docs/results.tex:
one done entry's section has status done, its folder line and its results.tex labels; a closed ask is not an open
question; a reopened entry is running with its step; the earlier section lists items no entry or section names.
    .venv-cpu/bin/python -m pytest tests/test_migrate_studies_done.py -q"""
import _tmpdir  # noqa: F401
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def _run(flag):
    return subprocess.run([os.path.join(ROOT, ".venv-cpu", "bin", "python"), "tools/migrate_studies.py", flag],
                          cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _sec(out, sid):
    return out.split("\n## %s:" % sid, 1)[1].split("\n## ", 1)[0]


def test_done_sections():
    import studies_index as si
    out = _run("--done")
    secs = dict(si.sections(out))
    assert len(secs) == 26
    s = _sec(out, "critical_batch")
    assert "- status: done" in s and "- folder: analysis/critical_batch/" in s and "par:cbs_horizon" in s
    assert "- next steps:" not in s                                        # a done section's steps are history
    c = _sec(out, "catalog_case")
    assert "questions closed" in c and "settled by D887" in c and "open questions to Joaquin" not in c
    assert not [q for q in si.open_questions(out) if q[0] not in ("orchestrator_kit", "llm_compare")]
    assert "- status: running" in _sec(out, "llm_compare")   # the off-shellness ask: no decision settles it
    k = _sec(out, "orchestrator_kit")
    assert "- status: running" in k and "waits on Joaquin" in k
    assert "- status: running" in _sec(out, "hp_defaults")


def test_earlier_section_lists_unmatched_items():
    out = _run("--earlier")
    assert out.startswith("\n## earlier: ") and "- status: done" in out
    assert "  - jz_archive_store: " in out and "  - critical_batch:" not in out
