"""A KIT one-loop virtual target is a loop pool, so a tree_r parent's fine-tune trains it on V/B (kit_benchmark step 33)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_kit_virt_is_loop_pool():
    from experiment import _is_loop_pool
    assert _is_loop_pool("kit_ee_tt__virt_finite") and _is_loop_pool("kit_ee_tt__virt_finite__hard")
    assert not _is_loop_pool("kit_ee_uug__me2") and not _is_loop_pool("kit_ee_tt__born_A") and not _is_loop_pool("ee_uu")
    assert _is_loop_pool("ee_uu_nlo")


if __name__ == "__main__":
    test_kit_virt_is_loop_pool()
