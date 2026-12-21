"""muP L-GATr-slim under training.loss=HETEROSC (preproc_settle, the L-GATr-slim Z+ng arm): the readout gives
[mu, sigma] with sigma = softplus of the pooled logit (as AmplitudeLLoCaWrapper); the sigma stage's freeze leaves only
the sigma row of the slim readout training; fine_tune.target_stats=own rewrites the slim readout so the fine-tune's
step-0 prediction is the parent's."""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import gzip
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base_experiment import BaseExperiment  # noqa: E402
from experiment import AmplitudeExperiment  # noqa: E402

MP, SP, MO, SO = 0.22, 5.47, 0.72, 0.74   # parent / own target mean and std


def _slim(loss, sign=False):
    from models.lgatr_slim_mup import MuPLGATrSlim
    from particle_ids import GLOBAL_PROPERTY_MATRIX as G
    from wrappers import AmplitudeLGATrSlimMuPWrapper
    net = MuPLGATrSlim(in_v_channels=1, out_v_channels=0, hidden_v_channels=8, in_s_channels=16, out_s_channels=1,
                       hidden_s_channels=16, num_blocks=2, num_heads=2, mlp_ratio=2, attn_ratio=2, loss=loss,
                       out_channels=1, sign_channel=sign)
    w = AmplitudeLGATrSlimMuPWrapper(net, token_size=0, d_particle_hidden=16)
    w.setup_particle_features(use_pids=False, property_matrix=G)
    with torch.no_grad():   # muP's zero-init readout would make every output 0: give it weights
        net.linear_out.readout_s.weight.normal_()
        net.linear_out.readout_s.bias.normal_()
    return w.eval()


def _batch(n_ev=6, n=5, seed=0):
    from particle_ids import global_encode
    g = torch.Generator().manual_seed(seed)
    p3 = torch.randn(n_ev * n, 3, generator=g)
    fm = torch.cat([p3.norm(dim=-1, keepdim=True), p3], -1)
    tok = torch.tensor(np.tile(global_encode(np.array([-11, 11, 2, -2, 21])), n_ev))
    return fm, tok, torch.arange(0, n_ev * n + 1, n)


def _run(w, b):
    fm, tok, ptr = b
    return w(fm, tok, 0.0, 1.0, ptr, process_ids=torch.zeros(len(ptr) - 1, dtype=torch.long))   # experiment._forward_lloca passes it


def test_heterosc_forward_gives_mu_and_sigma():
    torch.manual_seed(0)
    w, b = _slim("HETEROSC"), _batch()
    out = _run(w, b)
    assert out.shape == (6, 2), out.shape
    assert w.net.linear_out.readout_s.out_features == 2
    # sigma is softplus of the per-event mean of the per-particle logit (sigma_after_pool)
    fm, tok, ptr = b
    with torch.no_grad():
        from wrappers import _block_diagonal_attn_mask
        z = w._run_net(fm, w._scalars(tok, fm, ptr, None), attn_mask=_block_diagonal_attn_mask(ptr, fm.device))
        zp = z.view(6, 5, 2).mean(1)
    torch.testing.assert_close(out[:, 0], zp[:, 0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out[:, 1], F.softplus(zp[:, 1]).clamp_min(1e-6), rtol=1e-5, atol=1e-6)
    assert (out[:, 1] > 0).all()
    # MSE keeps the one-channel readout and (B, 1) output
    torch.manual_seed(0)
    m = _slim("MSE")
    assert m.net.linear_out.readout_s.out_features == 1 and _run(m, b).shape == (6, 1)


def test_sigma_stage_freeze_trains_only_sigma_row():
    torch.manual_seed(0)
    s = type("S", (), {})()
    s.cfg = OmegaConf.create({"model": {"net": {"out_channels": 1}}})
    s.model = _slim("HETEROSC")
    AmplitudeExperiment._freeze_all_but_sigma_head(s)
    train = [n for n, p in s.model.named_parameters() if p.requires_grad]
    assert sorted(train) == ["net.linear_out.readout_s.bias", "net.linear_out.readout_s.weight"], train
    _run(s.model, _batch()).sum().backward()
    lin = s.model.net.linear_out.readout_s
    assert (lin.weight.grad[0] == 0).all() and lin.bias.grad[0] == 0          # mu row zeroed
    assert lin.weight.grad[1].abs().sum() > 0 and lin.bias.grad[1] != 0        # sigma row trains


class _Stub:
    _load_pretrained_weights = BaseExperiment._load_pretrained_weights
    _map_head_to_own_stats = BaseExperiment._map_head_to_own_stats

    def __init__(self):
        self.cfg = OmegaConf.create({"seed": 42, "training": {"loss": "HETEROSC"}, "model": {"net": {}},
                                     "fine_tune": {"target_stats": "own", "grow_width": False, "shrink_perturb": None}})
        torch.manual_seed(1)
        self.model = _slim("HETEROSC")
        self.device = "cpu"
        self.prepd_mean, self.prepd_std = [MO], [SO]


def test_head_map_rewrites_slim_readout():
    torch.manual_seed(0)
    parent = _slim("HETEROSC")
    with torch.no_grad():
        parent.net.linear_out.readout_s.bias[1] = -9.0          # a trained parent's small sigma
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "models"))
        json.dump({"prepd_mean": [MP] * 3, "prepd_std": [SP] * 3}, open(os.path.join(tmp, "data_stats.json"), "w"))
        OmegaConf.save(OmegaConf.create({"training": {"loss": "HETEROSC"}}), os.path.join(tmp, "config.yaml"))
        p = os.path.join(tmp, "models", "m.pt.gz")
        with gzip.open(p, "wb") as f:
            torch.save({"model": parent.state_dict()}, f)
        s = _Stub()
        s._load_pretrained_weights(p)
    b = _batch(seed=3)
    with torch.no_grad():
        op, oo = _run(parent, b), _run(s.model, b)
    torch.testing.assert_close(MO + SO * oo[:, 0], MP + SP * op[:, 0], rtol=0, atol=1e-4)   # y exactly the parent's
    torch.testing.assert_close(SO * oo[:, 1], SP * op[:, 1], rtol=1e-3, atol=0)             # sigma in y units


def test_lorentz_invariant():
    """The lgatr 2.0 port keeps the output a Lorentz scalar: a boost of every momentum leaves mu and sigma."""
    from lloca.utils.rand_transforms import rand_lorentz
    torch.manual_seed(0)
    w = _slim("HETEROSC").double()
    fm, tok, ptr = _batch()
    L = rand_lorentz((1,), dtype=torch.float64)[0]
    a, b = w(fm.double(), tok, 0.0, 1.0, ptr), w(fm.double() @ L.T, tok, 0.0, 1.0, ptr)
    torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-9)


def test_float64_padded_attention():
    """training.dtype=float64 (job_kit.sh): the slim wrapper runs per-event attention in the padded layout
    (build_pair_ctx), equal to the dense block-diagonal mask in float64, with mixed event sizes."""
    torch.manual_seed(0)
    w = _slim("HETEROSC").double()
    fm, tok, _ = _batch(n_ev=4, n=5)
    ptr = torch.tensor([0, 5, 8, 14, 20])   # 5, 3, 6, 6 particles
    fm = fm.double()
    with torch.no_grad():
        out = w(fm, tok, 0.0, 1.0, ptr)
        from wrappers import _block_diagonal_attn_mask, _pool_events
        sc = w._scalars(tok, fm, ptr, None)
        dense = _pool_events(w._run_net(fm, sc, attn_mask=_block_diagonal_attn_mask(ptr, fm.device)), ptr)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out[:, 0], dense[:, 0], rtol=1e-10, atol=1e-12)


def _lgatr144():
    """lgatr 1.4.4's L-GATr-slim (the net of tab:arch), imported as lgatr144 from the wheel in tests/fixtures."""
    import importlib
    import zipfile
    whl = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "lgatr-1.4.4-py3-none-any.whl")
    root = tempfile.mkdtemp()
    with zipfile.ZipFile(whl) as z:
        z.extractall(root)
    os.rename(os.path.join(root, "lgatr"), os.path.join(root, "lgatr144"))   # its imports are all relative
    sys.path.insert(0, root)
    return importlib.import_module("lgatr144.nets.lgatr_slim")


def test_port_matches_lgatr_144():
    """The lgatr 2.0 port is lgatr 1.4.4's slim net: with 1.4.4's weights copied in (vectors (..., 4, c) here,
    (..., c, 4) there) the outputs agree, and at the Z+ng base config's 52/104 channels, 8 blocks, 2 heads the parameter count is
    1.4.4's (no norm gains, the qkv bias kept)."""
    from models.lgatr_slim_mup import MuPLGATrSlim
    old = _lgatr144()
    kw = dict(in_v_channels=1, out_v_channels=0, hidden_v_channels=8, in_s_channels=16, out_s_channels=1,
              hidden_s_channels=16, num_blocks=2, num_heads=2, mlp_ratio=2, attn_ratio=2)
    torch.manual_seed(0)
    ref = old.LGATrSlim(**kw).double()
    new = MuPLGATrSlim(**kw, parametrization="sp").double()   # sp: stock readout and 1/sqrt(d) logits, as 1.4.4
    sd = {k: v for k, v in ref.state_dict().items() if not k.endswith("metric")}
    missing, unexpected = new.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.endswith("metric") for k in missing), (missing, unexpected)
    v, s = torch.randn(3, 5, 1, 4, dtype=torch.float64), torch.randn(3, 5, 16, dtype=torch.float64)
    ov, os_ = ref(v, s)
    nv, ns = new(v, s)
    torch.testing.assert_close(ns, os_, rtol=1e-10, atol=1e-12)
    # fresh init: scalar biases drawn as 1.4.4's nn.Linear default (2.0 zeroes them), same spread layer by layer
    fresh_new, fresh_old = MuPLGATrSlim(**kw, parametrization="sp"), old.LGATrSlim(**kw)
    bn = {k: p for k, p in fresh_new.named_parameters() if k.endswith("linear_s.bias")}
    bo = {k: p for k, p in fresh_old.named_parameters() if k.endswith("linear_s.bias")}
    assert bn.keys() == bo.keys() and all(p.abs().max() > 0 for p in bn.values()), (bn.keys(), bo.keys())
    for k in bn:   # uniform(-b, b): both bounded by the same 1/sqrt(fan_in)
        b = 1.0 / dict(fresh_new.named_modules())[k[:-len(".bias")]].in_features ** 0.5
        assert bn[k].abs().max() <= b and bo[k].abs().max() <= b and (bn[k].numel() < 8 or bn[k].abs().max() > 0.3 * b), k
    wide = dict(kw, hidden_v_channels=52, hidden_s_channels=104, num_blocks=8)   # zng_slim_base_config.yaml
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(MuPLGATrSlim(**wide)) == n(old.LGATrSlim(**wide)), (n(MuPLGATrSlim(**wide)), n(old.LGATrSlim(**wide)))


def test_port_matches_lgatr_latest():
    """layout="2.0" is upstream lgatr's current L-GATr-slim (2.0.0's slim layers, unchanged on main through 86d3fb8,
    2026-10-08; checked 2026-12-01 against every branch and pull request): with its weights copied in, the outputs
    agree, the parameter count and the frozen dead tail (out_v_channels=0) are upstream's."""
    from lgatr.nets.slim import LGATrSlim
    from models.lgatr_slim_mup import MuPLGATrSlim
    kw = dict(in_v_channels=1, out_v_channels=0, hidden_v_channels=8, in_s_channels=16, out_s_channels=1,
              hidden_s_channels=16, num_blocks=2, num_heads=2, mlp_ratio=2, attn_ratio=2)
    torch.manual_seed(0)
    ref = LGATrSlim(**kw).double()
    new = MuPLGATrSlim(**kw, layout="2.0", parametrization="sp").double()
    with torch.no_grad():   # upstream zero-inits biases and gains are ones: randomise so every parameter is compared
        for p in ref.parameters():
            p.add_(0.1 * torch.randn_like(p))
    sd = {k: v for k, v in ref.state_dict().items() if not k.endswith("metric")}
    missing, unexpected = new.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.endswith("metric") for k in missing), (missing, unexpected)
    v, s = torch.randn(3, 5, 1, 4, dtype=torch.float64), torch.randn(3, 5, 16, dtype=torch.float64)
    torch.testing.assert_close(new(v, s)[1], ref(v, s)[1], rtol=1e-10, atol=1e-12)
    frozen = lambda m: sorted(k for k, p in m.named_parameters() if not p.requires_grad)   # noqa: E731
    assert frozen(new) == frozen(ref) and frozen(ref), (frozen(new), frozen(ref))
    wide = dict(kw, hidden_v_channels=52, hidden_s_channels=104, num_blocks=8)
    n = lambda m: sum(p.numel() for p in m.parameters())   # noqa: E731
    assert n(MuPLGATrSlim(**wide, layout="2.0")) == n(LGATrSlim(**wide))
    fresh = MuPLGATrSlim(**kw, layout="2.0", parametrization="sp")   # upstream init: scalar biases zero
    assert all(p.abs().max() == 0 for k, p in fresh.named_parameters() if k.endswith("linear_s.bias"))



def test_fine_tune_refuses_other_slim_layout():
    """base_experiment._check_slim_layout: a parent of the other slim layout (a config without the key is 1.4.4)."""
    from base_experiment import _check_slim_layout
    run = tempfile.mkdtemp()
    os.makedirs(os.path.join(run, "models"))
    ck = os.path.join(run, "models", "model_run0_best.pt.gz")
    slim = {"_target_": "models.lgatr_slim_mup.MuPLGATrSlim"}
    child = lambda **kw: OmegaConf.create({"model": {"net": dict(slim, **kw)}})   # noqa: E731
    for parent, kid, ok in (({}, {}, True), ({}, {"layout": "2.0"}, False), ({"layout": "2.0"}, {"layout": "2.0"}, True),
                            ({"layout": "2.0"}, {}, False)):
        OmegaConf.save(OmegaConf.create({"model": {"net": dict(slim, **parent)}}), os.path.join(run, "config.yaml"))
        try:
            _check_slim_layout(child(**kid), ck)
            assert ok, (parent, kid)
        except ValueError:
            assert not ok, (parent, kid)
    OmegaConf.save(OmegaConf.create({"model": {"net": {"_target_": "models.lloca.LLOCAMuPTransformer"}}}),
                   os.path.join(run, "config.yaml"))
    _check_slim_layout(child(layout="2.0"), ck)   # a non-slim parent is left to the loader


def test_xformers_path_matches_dense_mask():
    """float32 with an xformers block-diagonal bias: the slim attention calls the kernel itself (lgatr 2.0's xformers
    backend needs torch>=2.4; CC runs 2.1.2, FA-ccin2p3-90a1cc78). The kernel is replaced by a reference that takes
    xformers' layout (1, N, H, C), its scale and the event lengths; the result equals the dense block-diagonal mask,
    with mixed event sizes and a head dim the kernel pads."""
    import models.lgatr_slim_mup as m

    class Bias:
        def __init__(self, lens):
            self.lens = lens

    def kernel(q, k, v, attn_bias, scale):
        assert q.dim() == 4 and q.shape[0] == 1 and q.shape[-1] % 8 == 0
        out, i = torch.zeros_like(q), 0
        for n in attn_bias.lens:
            s = torch.einsum("nhc,mhc->hnm", q[0, i:i + n], k[0, i:i + n]) * scale
            out[0, i:i + n] = torch.einsum("hnm,mhc->nhc", s.softmax(-1), v[0, i:i + n])
            i += n
        return out

    torch.manual_seed(0)
    w = _slim("HETEROSC")
    fm, tok, _ = _batch(n_ev=4, n=5)
    ptr = torch.tensor([0, 5, 8, 14, 20])
    saved = m.memory_efficient_attention
    m.memory_efficient_attention = kernel
    try:
        with torch.no_grad():
            from wrappers import _block_diagonal_attn_mask
            sc = w._scalars(tok, fm, ptr, None)
            fast = w._run_net(fm, sc, attn_bias=Bias([5, 3, 6, 6]))
            dense = w._run_net(fm, sc, attn_mask=_block_diagonal_attn_mask(ptr, fm.device))
    finally:
        m.memory_efficient_attention = saved
    torch.testing.assert_close(fast, dense, rtol=1e-5, atol=1e-6)

if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"{name} OK")


def test_sign_channel_rows_mu_sign_sigma():
    """training.sign_head under HETEROSC on slim (experiment sets model.net.sign_channel): readout rows [mu, sign,
    sigma]; the wrapper returns mu and the sign logit as pooled, sigma softplus-ed; the sigma stage trains the last row."""
    torch.manual_seed(0)
    w, b = _slim("HETEROSC", sign=True), _batch()
    assert w.net.linear_out.readout_s.out_features == 3
    out = _run(w, b)
    assert out.shape == (6, 3), out.shape
    fm, tok, ptr = b
    with torch.no_grad():
        from wrappers import _block_diagonal_attn_mask
        z = w._run_net(fm, w._scalars(tok, fm, ptr, None), attn_mask=_block_diagonal_attn_mask(ptr, fm.device))
        zp = z.view(6, 5, 3).mean(1)
    torch.testing.assert_close(out[:, :2], zp[:, :2], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out[:, 2], F.softplus(zp[:, 2]).clamp_min(1e-6), rtol=1e-5, atol=1e-6)
    try:
        _slim("MSE", sign=True)
        raise AssertionError("sign_channel without HETEROSC must be refused")
    except AssertionError as e:
        assert "sign row" in str(e)


def test_llrd_param_groups_on_slim():
    """fine_tune.layer_decay on slim (FA-ccin2p3-cef26729: build_ft_param_groups read model.net.net, LLoCa's layout):
    the readout gets the full lr, each block one decay step more, every trainable parameter in exactly one group."""
    from fine_tune import build_ft_param_groups
    torch.manual_seed(0)
    w = _slim("HETEROSC", sign=True)
    g = build_ft_param_groups(w, base_lr=1.0, lr_scale=1.0, layer_decay=0.5)
    ids = [id(p) for x in g for p in x["params"]]
    assert sorted(ids) == sorted(id(p) for p in w.parameters() if p.requires_grad) and len(ids) == len(set(ids))
    lr = {id(p): x["lr"] for x in g for p in x["params"]}
    assert all(lr[id(p)] == 1.0 for p in w.net.linear_out.parameters())
    assert all(lr[id(p)] == 0.5 for p in w.net.blocks[-1].parameters() if p.requires_grad)
    assert all(lr[id(p)] == 0.25 for p in w.net.blocks[-2].parameters() if p.requires_grad)


def test_head_lr_scale_mu_row():
    """fine_tune.head_lr_scale (ft_edge step 17): the mu row of the readout moves s x its AdamW update, the sigma row and
    the body as without the key; s = 1 is bit-identical to no key; a Muon or weight-decayed group is refused."""
    from base_experiment import BaseExperiment
    from omegaconf import OmegaConf

    def run(ft, wd=0.0):
        torch.manual_seed(0)
        w = _slim("HETEROSC")
        stub = type("S", (), {"_init_mu_row_scale": BaseExperiment._init_mu_row_scale,
                              "_optimizer_step": BaseExperiment._optimizer_step})()
        stub.cfg, stub.model = OmegaConf.create({"fine_tune": ft}), w.net
        stub.optimizer = torch.optim.AdamW(w.net.parameters(), lr=1e-2, weight_decay=wd)
        stub._init_mu_row_scale()
        torch.manual_seed(1)
        x = torch.randn(4, 3, w.net.linear_out.readout_s.in_features)
        out = w.net.linear_out.readout_s(x)   # rows [mu, sigma]; the body's grads enter through the blocks' own test
        (out[..., 0].square().mean() + out[..., 1].exp().mean()).backward()
        return stub, w.net.linear_out.readout_s

    def step(ft, wd=0.0):
        stub, rs = run(ft, wd)
        w0, b0 = rs.weight.detach().clone(), rs.bias.detach().clone()
        stub._optimizer_step()
        return w0, b0, rs.weight.detach().clone(), rs.bias.detach().clone()
    w0, b0, w1, b1 = step({})
    a = step({"head_lr_scale": 1.0})
    assert torch.equal(a[2], w1) and torch.equal(a[3], b1), "scale 1 not bit-identical to no key"
    z = step({"head_lr_scale": 0.0})
    assert torch.equal(z[2][0], w0[0]) and torch.equal(z[3][0], b0[0]), "scale 0 moved the mu row"
    assert torch.equal(z[2][1], w1[1]) and not torch.equal(z[2][1], w0[1]), "the sigma row did not move as without the key"
    t = step({"head_lr_scale": 0.1})
    assert torch.allclose(t[2][0] - w0[0], 0.1 * (w1[0] - w0[0]), atol=1e-7), "scale 0.1 is not a tenth of the update"
    try:
        step({"head_lr_scale": 0.0}, wd=0.1)
    except AssertionError as e:
        assert "weight decay" in str(e)
    else:
        raise AssertionError("a weight-decayed readout group was not refused")


def test_slim_asym_factor_head():
    """model.input_asym_factor on L-GATr slim (loop_transfer_uudd step 14, Kraemer's Maitre arm): the net's extra row
    [mu, alpha, sign, sigma] leaves before the pool, the output is [mu, sign, sigma]; with every term off
    (data.target_over_born) mu is the bounded regular readout alone; with the terms on (one loop, initial-state
    dipoles) the per-particle coefficient row gets a gradient."""
    from models.lgatr_slim_mup import MuPLGATrSlim
    from particle_ids import GLOBAL_PROPERTY_MATRIX as G, global_encode
    from wrappers import AmplitudeLGATrSlimMuPWrapper, _ASYM_BOUND, _block_diagonal_attn_mask
    torch.manual_seed(0)
    net = MuPLGATrSlim(in_v_channels=1, out_v_channels=0, hidden_v_channels=8, in_s_channels=20, out_s_channels=1,
                       hidden_s_channels=16, num_blocks=2, num_heads=2, mlp_ratio=2, attn_ratio=2, loss="HETEROSC",
                       out_channels=1, sign_channel=True, extra_main=1)
    w = AmplitudeLGATrSlimMuPWrapper(net, token_size=0, d_particle_hidden=16, input_asym_factor=True,
                                     input_asym_initial=True)
    w.setup_particle_features(use_pids=False, property_matrix=G)
    assert net.linear_out.readout_s.out_features == 4
    with torch.no_grad():
        net.linear_out.readout_s.weight.normal_()
        net.linear_out.readout_s.bias.normal_()
    sd = 2.5
    w.asym_sd.fill_(sd)
    w.asym_out.copy_(torch.tensor([0.0, sd], dtype=torch.float64))
    th = torch.tensor([0.3, 1.1, 2.0, 3.1])   # u u~ -> d d~ at sqrt(s) = 2, the last one near the backward limit
    E = torch.ones_like(th)
    z0 = torch.zeros_like(th)
    fm = torch.stack([torch.stack([E, z0, z0, E], -1), torch.stack([E, z0, z0, -E], -1),
                      torch.stack([E, th.sin(), z0, th.cos()], -1), torch.stack([E, -th.sin(), z0, -th.cos()], -1)],
                     1).reshape(-1, 4)
    tok = torch.tensor(np.tile(global_encode(np.array([2, -2, 1, -1])), 4))
    ptr = torch.arange(0, 17, 4)
    orders = torch.tensor([[1.0, 0.0, 2.0, 0.0]] * 4)   # one QCD loop
    out = w(fm, tok, 0.0, 1.0, ptr, order_labels=orders)
    assert out.shape == (4, 3) and torch.isfinite(out).all(), out
    # terms off: mu = B tanh(mu_raw / B), mu_raw the pooled mu row
    w.asym_terms_off = True
    off = w(fm, tok, 0.0, 1.0, ptr, order_labels=orders)
    with torch.no_grad():
        zr = w._run_net(fm, w._scalars(tok, fm, ptr, orders), attn_mask=_block_diagonal_attn_mask(ptr, fm.device))
        mu_raw = zr.view(4, 4, 4).mean(1)[:, 0].double()
    torch.testing.assert_close(off[:, 0].double(), _ASYM_BOUND * torch.tanh(mu_raw / _ASYM_BOUND), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(off[:, 1:], out[:, 1:])
    # u u~ -> d d~ has no singular term at one loop (no D_t on): mu is the regular readout there too
    w.asym_terms_off = False
    torch.testing.assert_close(w(fm, tok, 0.0, 1.0, ptr, order_labels=orders), off)
    # g g -> t t~ (Coulomb 1/beta and Sudakov log^2 on the tops): the coefficient row (readout row 1) trains through mu
    pt = (1 - 0.8625 ** 2) ** 0.5   # m_t / (sqrt(s)/2) = 172.5 / 200
    fm_t = fm.view(4, 4, 4).clone()
    fm_t[:, 2:, 1:] *= pt
    tok_t = torch.tensor(np.tile(global_encode(np.array([21, 21, 6, -6])), 4))
    w.zero_grad()
    w(fm_t.reshape(-1, 4), tok_t, 0.0, 1.0, ptr, order_labels=orders)[:, 0].sum().backward()
    assert net.linear_out.readout_s.weight.grad[1].abs().sum() > 0
