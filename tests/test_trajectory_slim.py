"""analysis/ft_edge/trajectory.py on an L-GATr slim net: the head lookup found 9 linear_out modules (the attention
layers' own) and refused (2026-12-14, the 19 loop_transfer_uudd step-35 runs), and the slim (vectors, scalars) tuples
must give one feature row per particle for the CKA and the refit. Replays both on a small real MuPLGATrSlim."""
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.lgatr_slim_mup import MuPLGATrSlim  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "analysis", "ft_edge"))
import trajectory as TJ  # noqa: E402


def _net():
    return MuPLGATrSlim(in_v_channels=1, out_v_channels=1, hidden_v_channels=4, in_s_channels=3, out_s_channels=1,
                        hidden_s_channels=8, num_blocks=2, num_heads=2, layout="2.0", parametrization="sp")


def test_head_is_the_nets_own_linear_out():
    net = _net()
    allnames = [n for n, _ in net.named_modules() if n.split(".")[-1] == "linear_out"]
    assert len(allnames) > 1   # the failure: the attention layers carry linear_out too
    heads = [n for n in allnames if not re.search(r"(^|\.)blocks\.\d+\.", n)]
    assert heads == ["linear_out"]
    assert TJ.group_of("net.blocks.0.attention.linear_out.linear_s.weight") == "block0"
    assert TJ.group_of("net.linear_out.readout_s.weight") == "head"


def test_slim_features_one_row_per_particle():
    net, n = _net(), 7
    store = {}
    net.linear_out.register_forward_hook(lambda m, i, o: store.__setitem__("head", tuple(x.detach() for x in i[:2])))
    net.blocks[0].register_forward_hook(lambda m, i, o: store.__setitem__("b0", tuple(x.detach() for x in o[:2])))
    with torch.no_grad():
        net(torch.randn(1, n, 1, 4), torch.randn(1, n, 3))
    for k, x in store.items():
        rows = torch.cat([p.reshape(n, -1) for p in x], 1)
        assert rows.shape[0] == n and rows.shape[1] == 4 * 4 + 8, (k, rows.shape)


if __name__ == "__main__":
    test_head_is_the_nets_own_linear_out()
    test_slim_features_one_row_per_particle()
    print("ok")


def test_swap_takes_only_the_head():
    """ft_edge step 17's swap read: the head of one checkpoint on the body of another"""
    a, b = _net().state_dict(), {k: v + 1 for k, v in _net().state_dict().items()}
    st = TJ.swap(a, b)
    for k, v in st.items():
        src = a if k.startswith("linear_out.") else b
        assert torch.equal(v, src[k]), k
    assert any(k.startswith("linear_out.") for k in st) and any(k.startswith("blocks.") for k in st)
