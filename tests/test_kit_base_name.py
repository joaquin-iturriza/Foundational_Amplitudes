"""A protocol-B run's dataset <name>__hard keeps its A run's frozen target_loop_line c, a (FA-jeanzay-d429c358 refitted
them on bulk+hard rows: c -1.51 a 0.9998 against the parent's -6.473 1.246): the fits are keyed by kit_base_name."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment import kit_base_name  # noqa: E402


def test_kit_base_name():
    assert kit_base_name("kit_ee_tt__virt_finite__hard") == "kit_ee_tt__virt_finite"
    assert kit_base_name("kit_ee_tt__virt_finite__valtest") == "kit_ee_tt__virt_finite"
    assert kit_base_name("kit_ee_tt__virt_finite") == "kit_ee_tt__virt_finite"
    assert kit_base_name("v4_bb_bb") == "v4_bb_bb"
