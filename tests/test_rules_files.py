"""The rules files after the 2026-12 rebuild (design C13): every old rule has a fate line, the standing section is
unchanged, the R6 conflict stays fixed, and the retired agent is not loaded."""
import os
import re
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FATE = os.path.join(REPO, "plan", "rules_fate_2026-12.txt")


def read(p):
    return open(os.path.join(REPO, p)).read()


def test_every_old_rule_has_a_fate():
    """T1..T19, W1..W28, C1..C8, G1..G9, R1..R18 and the shared S rules (talking S1-S3, clusters S1-S10)"""
    lines = open(FATE).read().splitlines()
    ids = [ln.split("|")[0].strip() for ln in lines if "|" in ln]
    want = ([f"T{i}" for i in range(1, 20)] + [f"W{i}" for i in range(1, 29)] + [f"C{i}" for i in range(1, 9)]
            + [f"G{i}" for i in range(1, 10)] + [f"R{i}" for i in range(1, 19)])
    for i in want:
        assert ids.count(i) == 1, i
    assert sum(1 for i in ids if re.fullmatch(r"S\d+", i)) == 13
    for ln in lines:
        if re.match(r"^[TWCGRS]\d+ +\|", ln):
            assert len(ln.split("|")) == 4, ln       # id | fate | evidence | where


def test_how_to_fix_section_unchanged():
    """Joaquin's standing section is kept as it was at 5fe86559b"""
    def section(text):
        return text.split("## How to fix and how to design", 1)[1].split("\n## ", 1)[0]
    old = subprocess.run(["git", "-C", REPO, "show", "5fe86559b:CLAUDE.md"], capture_output=True, text=True).stdout
    assert section(read("CLAUDE.md")) == section(old)


def test_his_2026_12_18_answers_kept():
    s = read("CLAUDE.md")
    assert "only when he specifically asks (2026-12-18)" in s
    assert "Every message that has a question for him ends with every question still open to him" in s


def test_r6_conflict_fixed_in_every_carrier():
    """his 2026-12-14 words: delta and MSE both shown; no carrier may keep "MSE only beside it" """
    assert re.search(r"they measure\s+different things", read("CLAUDE.md"))
    for d in (".claude/context", ".claude/agents", ".claude/skills/figure-style"):
        for root, _, files in os.walk(os.path.join(REPO, d)):
            for f in files:
                if f.endswith((".md", ".txt")):
                    assert "only beside it" not in open(os.path.join(root, f)).read(), os.path.join(root, f)


def test_compact_worker_retired():
    assert not os.path.exists(os.path.join(REPO, ".claude/agents/compact-worker.md"))
    # Claude Code loads agent files from subdirectories of .claude/agents/, so retired ones live outside it
    assert not os.path.exists(os.path.join(REPO, ".claude/agents/retired"))
    assert os.path.exists(os.path.join(REPO, "plan/retired/agents/compact-worker.md"))


def test_reference_list_names_existing_sections():
    s = read("CLAUDE.md").split("<!-- index -->", 1)[1]
    for name in re.findall(r"`(fa-[a-z-]+\.txt)`", s):
        assert os.path.exists(os.path.join(REPO, ".claude/context", name)), name
