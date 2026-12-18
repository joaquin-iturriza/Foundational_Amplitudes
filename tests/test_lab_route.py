"""labllm's cited lookups and lab_llm_trial's check material (D541); plan.lab_route's cases went with tools/plan.py
(design H12, tools/retired/tests/test_plan_cases_from_kept_tests.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))


def test_lookup_items_checked_against_the_copy(tmp_path):
    import labllm
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "a.py").write_text("class Foo:\n    def bar(self):\n        pass\n")
    (tmp_path / ".claude" / "hooks").mkdir(parents=True)
    (tmp_path / ".claude" / "hooks" / "x.py").write_text("def name():\n    pass\n")
    got = labllm.cited(str(tmp_path), "`tools/a.py:bar`\n%s/tools/a.py:Foo\ntools/a.py:baz\ntools/b.py:bar\n"
                       ".claude/hooks/x.py:name\n./tools/a.py:bar\n" % tmp_path)
    assert got == [("tools/a.py:bar", True), ("tools/a.py:Foo", True), ("tools/a.py:baz", False), ("tools/b.py:bar", False),
                   (".claude/hooks/x.py:name", True), ("tools/a.py:bar", True)]


def test_cheap_check_material():
    import lab_llm_trial as lt
    assert lt.excerpt("a\nb\nboom at 12\nc", "boom at 12", 1) == "2: b\n3: boom at 12\n4: c" and lt.excerpt("a", "zz") == ""
    c = lt.compact(" f | 2 +-", "+x", "ok t_a\nPASS  M4: a failed item\nFAILED t_b")
    assert "== test: 1 failure lines, 2 pass lines" in c and c.index("FAILED t_b") < c.index("ok t_a")
    c = lt.compact("", "", "ERROR collecting tests/x.py\n1 error in 0.1s\nok t_a", rc=2)
    assert "== test: 2 failure lines, 1 pass lines" in c and c.rstrip().endswith("test rc 2")
