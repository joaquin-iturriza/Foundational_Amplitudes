"""guardrails D1: a legend entry or axis label naming our bookkeeping is a style breach (send_check refuses the
figure): the labels Joaquin objected to on 2026-12-01 08:15 ("'Nats'?", "best catalog model", "mapped event",
"network floor")."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plot_style as ps  # noqa: E402


def warns(labels, xlabel="$t$", ylabel=r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"):
    fig, ax = ps.figure()
    for i, l in enumerate(labels):
        ax.plot([0, 1], [i, i + 1], label=l)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend()
    return [w for w in ps.style_warnings(fig) if "bookkeeping" in w]


def test_nats_axis_refused():
    # tools/kit_curves.py at b7763dea3, the curve figures of 12-01 08:15
    assert warns(["fine-tuned"], xlabel="training step", ylabel="loss (negative\nlog-likelihood, nats)")


@pytest.mark.parametrize("lab", ["best catalog model", "mapped event", "network floor", "learned", "probe"])
def test_procedure_words_refused(lab):
    assert warns([lab, "from scratch"])


def test_physics_labels_pass():
    assert warns(["from scratch", "fine-tuned", "quantum numbers", "particle IDs", r"$e^+e^-\to t\bar t$"]) == []


@pytest.mark.parametrize("lab", [r"scratch, $\eta$, $B$ searched", "pretrained, search", "from law", "law"])
def test_search_and_law_words_refused(lab):
    # 2026-12-07, Joaquin: "I said I didn't care about the searches, why would you put it in the label?"
    assert warns([lab, "from scratch"])
