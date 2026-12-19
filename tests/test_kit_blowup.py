"""tools/kit_curves.blowup: a KIT run is flagged only when validation and training jump together and do not recover."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.kit_curves import blowup

FALL = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]


def test_val_jump_alone_is_clean():
    v = FALL[:4] + [2.0] + FALL[5:]          # 20x validation jump, training smooth
    assert blowup(v, FALL)["verdict"] == "clean"


def test_joint_jump_not_recovered_blew_up():
    v = FALL[:4] + [2.0, 1.5, 1.0]
    t = FALL[:4] + [2.0, 1.5, 1.0]
    b = blowup(v, t)
    assert b["verdict"] == "blew up" and b["joint"][0] == 4 and not b["recovered"]


def test_joint_jump_recovered_is_clean():
    v = FALL[:4] + [2.0, 0.05, 0.01]
    assert blowup(v, list(v))["verdict"] == "clean"


def test_best_after_jump_recovered_even_if_last_is_higher():
    v = [1, .5, .2, .1, 2.0, .05, .12]       # best .05 after the jump, last .12 above the pre-jump .1
    assert blowup(v, list(v))["verdict"] == "clean"


def test_no_train_curve():
    assert blowup(FALL, None)["verdict"] == "no train curve"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")


def test_signed_curve_refused():
    import pytest
    with pytest.raises(ValueError):
        blowup([1.0, -0.5, -1.0], [1.0, 0.5, 0.2])
    with pytest.raises(ValueError):
        blowup([1.0, 0.5, 0.2], [-9.0, -9.1, -9.2])


def test_jump_threshold_param():
    # a 3x joint unrecovered rise: clean at the rule's 5x, blew up at a 2x sensitivity read
    v = [1.0, 0.5, 1.5, 1.5, 1.5]
    assert blowup(v, list(v))["verdict"] == "clean"
    assert blowup(v, list(v), 2.0)["verdict"] == "blew up"
