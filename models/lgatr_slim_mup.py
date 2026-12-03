"""μP-aware L-GATr-slim.

Reuses the unchanged sub-layers from ``lgatr.layers.slim_layers`` (lgatr 2.0: ``SlimLinear``,
``SlimBlock``'s norms and MLP, ``SlimSelfAttention``'s projections) and overrides
only the two things μP needs to control:

* attention: μP scales the logits by ``1/d`` instead of ``1/sqrt(d)``. Here the
  per-head key dimension grows with the width (``hidden_v/s_channels`` with a fixed
  ``num_heads``), so this is *load-bearing* (unlike the LLoCa transformer where the
  per-head dim is fixed). Implemented by pre-scaling the queries by ``d**-0.5`` so
  the backend's own ``d**-0.5`` composes to ``1/d`` -- backend-agnostic.
* readout: the final ``Linear`` divides its output by the input width multiplier
  (the μP ``1/width`` output scaling), like ``mup.MuReadout`` does for ``nn.Linear``.

The width axis is ``(hidden_v_channels, hidden_s_channels)``, scaled together. Base
shapes are computed automatically in ``__init__`` by the ``lloca.mup`` decorator
(base/delta = half/full of a fixed reference width), so no .bsh files or manual
base/delta models. Call ``lloca.mup.finalize(model)`` on the full wrapped model and
optimize with ``lloca.mup.MuAdamW``.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# Unchanged sub-layers from the stock slim net (lgatr 2.0: lgatr.layers.slim_layers; hidden vectors channel-last,
# (..., 4, channels), the public interface (..., channels, 4) as lgatr.nets.slim.LGATrSlim).
from lgatr.layers.slim_layers import (
    SlimBlock,
    SlimGLU,
    SlimLinear as Linear,
    SlimSelfAttention,
    _call_attention,
    _freeze_dead_tail,
    _post_attention_reshape,
)
from mup import MuReadout

from lloca.mup import mup_parametrized

from models.attention_lloca_mup import _pair_ctx_attention

try:
    from xformers.ops import memory_efficient_attention
except ImportError:
    memory_efficient_attention = None


def _xformers_block_attention(q, k, v, attn_bias):
    """xformers block-diagonal attention at the backend's 1/sqrt(d), as lgatr 2.0's xformers backend computes it.
    lgatr 2.0 refuses that backend below torch 2.4 (its torch.compile custom op), and CC's env runs torch 2.1.2
    (catalog_case FA-ccin2p3-90a1cc78 failed at step 0), so the same kernel is called here as LLoCa calls it.
    q, k, v: (1, H, N, C); the head dim is zero-padded to a multiple of 8 for the kernel's alignment, as lgatr does."""
    *lead, H, N, C = q.shape
    pad = -C % 8
    q, k, v = (F.pad(t, (0, pad)).reshape(1, H, N, C + pad).transpose(1, 2).contiguous() for t in (q, k, v))
    out = memory_efficient_attention(q, k, v, attn_bias=attn_bias, scale=C ** -0.5)
    return out[..., :C].transpose(1, 2).reshape(*lead, H, N, C)


class MuPSelfAttention(SlimSelfAttention):
    """Slim self-attention with μP (1/d) logit scaling via query pre-scaling."""

    def __init__(self, *args, mup_attention=True, layout="1.4.4", **kwargs):
        super().__init__(*args, **kwargs)
        self.mup_attention = mup_attention
        # lgatr 1.4.4's qkv projection carries a scalar bias (2.0: bias=False)
        if layout == "1.4.4":
            self.linear_in = Linear(in_v_channels=self.linear_in._in_v_channels,
                                    out_v_channels=self.linear_in._out_v_channels,
                                    in_s_channels=self.linear_in._in_s_channels,
                                    out_s_channels=self.linear_in._out_s_channels, bias=True, initialization="small")

    def forward(self, vectors, scalars, **attn_kwargs):
        qkv_v, qkv_s = self.linear_in(vectors, scalars)
        q, k, v = self._pre_attention_reshape(qkv_v, qkv_s)
        # μP: q -> q / sqrt(d) so the backend's 1/sqrt(d) composes to 1/d (d = key dim).
        if self.mup_attention:
            q = q * q.shape[-1] ** -0.5
        pair_ctx = attn_kwargs.pop("pair_ctx", None)
        if pair_ctx is not None:   # float64: padded per-event attention at the backend's 1/sqrt(d) (q pre-scaled above)
            out = _pair_ctx_attention(q, k, v, pair_ctx, q.shape[-1] ** -0.5)
        elif attn_kwargs.get("attn_bias") is not None:
            out = _xformers_block_attention(q, k, v, attn_kwargs["attn_bias"])
        else:
            out = _call_attention(q, k, v, **attn_kwargs)
        h_v, h_s = _post_attention_reshape(out, self.hidden_v_channels)
        out_v, out_s = self.linear_out(h_v, h_s)
        if self.dropout is not None:
            out_v, out_s = self.dropout(out_v, out_s)
        return out_v, out_s


class _GLU144(SlimGLU):
    """lgatr 1.4.4's vector gate: the Minkowski product without 2.0's 1/2 factor."""

    def _get_inner_product(self, v_gates_1, v_gates_2):
        return 2.0 * super()._get_inner_product(v_gates_1, v_gates_2)


class MuPBlock(SlimBlock):
    """Slim block (pre-norm attention + MLP, residual) using μP attention.

    layout "1.4.4": lgatr 1.4.4's LGATrSlimBlock (the net of tab:arch): one gate nonlinearity for scalars and vectors,
    norms without learned gains, a biased qkv projection, the 1.4.4 vector gate and exact gelu
    (tests/test_slim_heterosc.py compares it with the 1.4.4 wheel). layout "2.0": upstream lgatr's current SlimBlock
    (2.0.0 and main at 86d3fb8, identical slim layers): sigmoid vector gate, learned norm gains, unbiased qkv,
    tanh gelu (tests/test_slim_heterosc.py compares it with lgatr.nets.slim.LGATrSlim)."""

    def __init__(self, v_channels, s_channels, num_heads, attn_ratio=1, dropout_prob=None, mup_attention=True,
                 layout="1.4.4", **kwargs):
        assert layout in ("1.4.4", "2.0"), layout
        if layout == "1.4.4":
            kwargs.update(nonlinearity_v=None, norm_elementwise_affine=False)
        super().__init__(v_channels, s_channels, num_heads, attn_ratio=attn_ratio, dropout_prob=dropout_prob, **kwargs)
        for m in self.mlp.modules() if layout == "1.4.4" else ():
            if type(m) is SlimGLU:
                m.__class__ = _GLU144   # shortcut: class swap keeps SlimMLP's construction; redo if lgatr changes SlimGLU
                if kwargs.get("nonlinearity", "gelu") == "gelu":   # 1.4.4: exact gelu (2.0's "gelu" is the tanh form)
                    m.nonlinearity = m.nonlinearity_v = nn.functional.gelu
        self.attention = MuPSelfAttention(v_channels=v_channels, s_channels=s_channels, num_heads=num_heads,
                                          attn_ratio=attn_ratio, dropout_prob=dropout_prob,
                                          mup_attention=mup_attention, layout=layout)


class MuPReadout(nn.Module):
    """μP output layer for vector+scalar features.

    The scalar output uses ``mup.MuReadout`` (handles the ``1/width`` scaling and the
    mup safety checks). The vector output is a zero-initialized ``weight_v`` matmul,
    with the same ``1/width`` scaling applied manually (there is no MuReadout for the
    raw vector parameter). Weights are zero-initialized, the μP readout convention.
    """

    def __init__(self, in_v_channels, out_v_channels, in_s_channels, out_s_channels):
        super().__init__()
        self.weight_v = nn.Parameter(torch.zeros(out_v_channels, in_v_channels))
        # scalar readout is optional (e.g. event generation has a vector-only output)
        self.readout_s = (
            MuReadout(in_s_channels, out_s_channels, readout_zero_init=True)
            if out_s_channels else None
        )

    def _fanin_mult(self):
        # width multiplier of the input (hidden) channels; 1.0 until shapes set. Use the
        # vector weight if it has rows, else the scalar readout weight (vector-only out
        # has an empty weight_v whose infshape is unreliable).
        w = self.weight_v if self.weight_v.shape[0] > 0 else (
            self.readout_s.weight if self.readout_s is not None else None)
        if w is not None and hasattr(w, "infshape"):
            return w.infshape[1].width_mult()
        return 1.0

    def forward(self, vectors, scalars):
        out_v = nn.functional.linear(vectors, self.weight_v)   # (..., 4, in_v) -> (..., 4, out_v)
        mult = self._fanin_mult()
        if mult != 1.0:
            out_v = out_v / mult
        out_s = self.readout_s(scalars) if self.readout_s is not None else None
        return out_v, out_s


@mup_parametrized
class MuPLGATrSlim(nn.Module):
    """L-GATr-slim with self-contained μP (width = hidden_v_channels/hidden_s_channels)."""

    # Fixed base/delta reference widths (vector, scalar). Width multiplier grows with
    # the target width so μP transfers; structure is c*(base) for c = 1, 2, 4, ...
    DEFAULT_MUP_SHAPES = (
        {"hidden_v_channels": 4, "hidden_s_channels": 8},
        {"hidden_v_channels": 8, "hidden_s_channels": 16},
    )

    def __init__(
        self,
        in_v_channels: int,
        out_v_channels: int,
        hidden_v_channels: int,
        in_s_channels: int,
        out_s_channels: int,
        hidden_s_channels: int,
        num_blocks: int,
        num_heads: int,
        nonlinearity: str = "gelu",
        mlp_ratio: int = 2,
        attn_ratio: int = 1,
        num_layers_mlp: int = 2,
        dropout_prob: float | None = None,
        checkpoint_blocks: bool = False,
        loss: str = "MSE",
        out_channels: int | None = None,
        layout: str = "1.4.4",
        sign_channel: bool = False,
        extra_main: int = 0,
        *,
        parametrization: str = "mup",
        mup_base_shapes: dict | None = None,
        mup_delta_shapes: dict | None = None,
    ):
        super().__init__()
        self.parametrization = parametrization
        self._checkpoint_blocks = checkpoint_blocks
        # HETEROSC as models/lloca.py: the scalar readout emits [mu, sigma logit] (2 * out_shape channels) and the
        # wrapper applies softplus to the pooled sigma (sigma_after_pool); out_channels is the experiment's name for
        # the target dimension (cfg.model.net.out_channels: sigma split, sigma stage), equal to out_s_channels
        assert out_channels is None or out_channels == out_s_channels, (out_channels, out_s_channels)
        self.loss = loss
        self.out_shape = out_s_channels
        self.sigma_after_pool = True
        # sign_channel (HETEROSC with training.sign_head; set by experiment.init_data), as models/lloca.py: one more
        # scalar readout row, the sign logit, between mu and sigma: rows [mu (k), sign (1), sigma (k)]
        assert not sign_channel or loss == "HETEROSC", "sign_channel is the HETEROSC readout's sign row"
        self.sign_channel = bool(sign_channel)
        if loss == "HETEROSC":
            out_s_channels = 2 * out_s_channels + int(self.sign_channel)
        # extra_main k, as models/lloca.py: k more per-particle rows after mu (model.input_asym_factor's coefficient
        # alpha_i), read by the wrapper before the pool: rows [mu (k), extra, sign (1), sigma (k)]
        self.extra_main = int(extra_main or 0)
        out_s_channels += self.extra_main

        self.linear_in = Linear(
            in_v_channels=in_v_channels, in_s_channels=in_s_channels,
            out_v_channels=hidden_v_channels, out_s_channels=hidden_s_channels,
        )
        self.blocks = nn.ModuleList(
            [
                MuPBlock(
                    v_channels=hidden_v_channels, s_channels=hidden_s_channels,
                    num_heads=num_heads, nonlinearity=nonlinearity, mlp_ratio=mlp_ratio,
                    attn_ratio=attn_ratio, num_layers_mlp=num_layers_mlp,
                    dropout_prob=dropout_prob, mup_attention=(parametrization == "mup"), layout=layout,
                )
                for _ in range(num_blocks)
            ]
        )
        readout_cls = MuPReadout if parametrization == "mup" else Linear
        self.linear_out = readout_cls(
            hidden_v_channels, out_v_channels, hidden_s_channels, out_s_channels
        )
        if num_blocks and layout == "2.0":   # upstream LGATrSlim: freeze last-block params no output reaches
            _freeze_dead_tail(self.blocks[-1].norm2, self.blocks[-1].mlp, out_v_channels, out_s_channels)
        # lgatr 1.4.4 keeps nn.Linear's default scalar bias (uniform +-1/sqrt(fan_in)); 2.0's SlimLinear zeroes it.
        # The muP MuReadout stays zero-initialized, as in both versions.
        for m in (self.modules() if layout == "1.4.4" else ()):
            if isinstance(m, Linear) and m.linear_s is not None and m.linear_s.bias is not None:
                bound = 1.0 / max(m.linear_s.in_features, 1) ** 0.5
                nn.init.uniform_(m.linear_s.bias, -bound, bound)

    def forward(self, vectors, scalars, **attn_kwargs):
        h_v, h_s = self.linear_in(vectors.transpose(-2, -1), scalars)   # (..., channels, 4) -> channel-last
        for block in self.blocks:
            if self._checkpoint_blocks:
                h_v, h_s = checkpoint(block, h_v, h_s, use_reentrant=False, **attn_kwargs)
            else:
                h_v, h_s = block(h_v, h_s, **attn_kwargs)
        out_v, out_s = self.linear_out(h_v, h_s)
        return out_v.transpose(-2, -1), out_s
