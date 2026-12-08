"""guardrails step 3: `plan ask` refuses a question on whether KIT two-loop numbers may be public (D901/D903)."""
import _tmpdir  # noqa: F401
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import plan  # noqa: E402

ASK = ("Scope: the KIT benchmark results we derive (our models' errors and predictions on KIT's test sets) have been "
       "committed to trunk, and the repo is PUBLIC. Do these fall under the confidentiality you asked for?")


def test_kit_public_ask_refused(monkeypatch):
    monkeypatch.setattr(plan, "decision", lambda d: {"in_force": True})
    assert "D901/D903" in plan.ask_kit_public(ASK)


def test_other_ask_and_no_decision(monkeypatch):
    monkeypatch.setattr(plan, "decision", lambda d: {"in_force": True})
    assert not plan.ask_kit_public("Scope: whether the Muon default applies to the lloca sweep")
    monkeypatch.setattr(plan, "decision", lambda d: None)
    assert not plan.ask_kit_public(ASK)
