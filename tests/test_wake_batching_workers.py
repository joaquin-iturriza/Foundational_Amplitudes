"""tools/wake_batching.py counts study-worker resumes apart from owners, one stream per study (design H12, C3)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import wake_batching as wb  # noqa: E402


def test_worker_study(tmp_path):
    def m(**k):
        p = tmp_path / ("%s.meta.json" % k["description"][:5])
        p.write_text(json.dumps(k))
        return str(p)
    assert wb.worker_study(m(agentType="study-worker", description="ft_edge: resume after its wait")) == "ft_edge"
    assert wb.worker_study(m(agentType="study-worker", description="hp_defaults resume")) == "hp_defaults"
    assert wb.worker_study(m(agentType="mechanical-worker", description="Fix own_words check")) is None
    assert wb.worker_study(str(tmp_path / "missing.meta.json")) is None
