"""
mamba_v3.py
===========
Faithful implementation of ge-xing/SegMamba's Tri-orientated Mamba (ToM, bimamba_type="v3")
from https://github.com/ge-xing/SegMamba/blob/main/mamba/mamba_ssm/modules/mamba_simple.py
built cleanly on top of upstream mamba_ssm (causal_conv1d_fn + selective_scan_fn) so it runs
on modern CUDA 12.4 / PyTorch 2.6 without breaking U-Mamba's upstream mamba_ssm installation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def _init_ssm_branch(d_inner: int, d_state: int, dt_rank: int, d_conv: int, conv_bias: bool,
                     dt_init: str, dt_scale: float, dt_min: float, dt_max: float,
                     dt_init_floor: float, factory_kwargs: dict):
    """Create and initialize one directional SSM branch (conv1d, x_proj, dt_proj, A_log, D)."""
    conv1d = nn.Conv1d(
        in_channels=d_inner,
        out_channels=d_inner,
        bias=conv_bias,
        kernel_size=d_conv,
        groups=d_inner,
        padding=d_conv - 1,
        **factory_kwargs,
    )
    x_proj = nn.Linear(d_inner, dt_rank + d_state * 2, bias=False, **factory_kwargs)
    dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

    dt_init_std = dt_rank ** -0.5 * dt_scale
    if dt_init == "constant":
        nn.init.constant_(dt_proj.weight, dt_init_std)
    elif dt_init == "random":
        nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
    else:
        raise NotImplementedError(f"Unsupported dt_init: {dt_init}")

    device = factory_kwargs.get("device")
    dt = torch.exp(
        torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
        + math.log(dt_min)
    ).clamp(min=dt_init_floor)
    inv_dt = dt + torch.log(-torch.expm1(-dt))
    with torch.no_grad():
        dt_proj.bias.copy_(inv_dt)
    dt_proj.bias._no_reinit = True

    A = repeat(
        torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
        "n -> d n",
        d=d_inner,
    ).contiguous()
    A_log = nn.Parameter(torch.log(A))
    A_log._no_weight_decay = True

    D = nn.Parameter(torch.ones(d_inner, device=device))
    D._no_weight_decay = True
    return conv1d, x_proj, dt_proj, A_log, D


class TriOrientatedMamba(nn.Module):
    """
    Drop-in Mamba(d_model, d_state, d_conv, expand, bimamba_type="v3", nslices=...)
    matching ge-xing/SegMamba/mamba/mamba_ssm/modules/mamba_simple.py.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank="auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
        use_fast_path: bool = True,
        layer_idx=None,
        device=None,
        dtype=None,
        bimamba_type: str = "v3",
        nslices: int = 5,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        assert bimamba_type == "v3", f"SegMamba expects bimamba_type='v3', got {bimamba_type}"

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.bimamba_type = bimamba_type
        self.nslices = nslices
        self.activation = "silu"

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

        # Forward branch
        self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D = _init_ssm_branch(
            self.d_inner, self.d_state, self.dt_rank, d_conv, conv_bias,
            dt_init, dt_scale, dt_min, dt_max, dt_init_floor, factory_kwargs,
        )
        # Reverse branch (_b)
        self.conv1d_b, self.x_proj_b, self.dt_proj_b, self.A_b_log, self.D_b = _init_ssm_branch(
            self.d_inner, self.d_state, self.dt_rank, d_conv, conv_bias,
            dt_init, dt_scale, dt_min, dt_max, dt_init_floor, factory_kwargs,
        )
        # Inter-slice branch (_s)
        self.conv1d_s, self.x_proj_s, self.dt_proj_s, self.A_s_log, self.D_s = _init_ssm_branch(
            self.d_inner, self.d_state, self.dt_rank, d_conv, conv_bias,
            dt_init, dt_scale, dt_min, dt_max, dt_init_floor, factory_kwargs,
        )

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def _run_branch(self, xz_branch, conv1d, x_proj, dt_proj, A_log, D, causal_conv1d_fn, selective_scan_fn):
        seqlen = xz_branch.shape[-1]
        x_b, z_b = xz_branch.chunk(2, dim=1)
        conv_w = rearrange(conv1d.weight, "d 1 w -> d w")
        if causal_conv1d_fn is not None and x_b.is_cuda:
            x_conv = causal_conv1d_fn(x=x_b.contiguous(), weight=conv_w, bias=conv1d.bias, activation=self.activation)
        else:
            x_conv = F.silu(conv1d(x_b)[..., :seqlen])

        x_dbl = x_proj(rearrange(x_conv, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(dt_proj.weight @ dt.t(), "d (b l) -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        A = -torch.exp(A_log.float())

        if selective_scan_fn is not None and x_conv.is_cuda:
            return selective_scan_fn(
                x_conv,
                dt,
                A,
                B,
                C,
                D.float(),
                z=z_b,
                delta_bias=dt_proj.bias.float(),
                delta_softplus=True,
                return_last_state=False,
            )

        # Pure PyTorch fallback strictly for CPU unit testing when CUDA kernels are unavailable
        from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
        return selective_scan_ref(
            x_conv.float(),
            dt.float(),
            A,
            B.float(),
            C.float(),
            D.float(),
            z=z_b.float(),
            delta_bias=dt_proj.bias.float(),
            delta_softplus=True,
        ).to(x_conv.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        try:
            from causal_conv1d import causal_conv1d_fn
        except ImportError:
            causal_conv1d_fn = None
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        except ImportError:
            selective_scan_fn = None

        batch, seqlen, _ = hidden_states.shape
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        out = self._run_branch(xz, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D,
                               causal_conv1d_fn, selective_scan_fn)
        out_b = self._run_branch(xz.flip([-1]), self.conv1d_b, self.x_proj_b, self.dt_proj_b, self.A_b_log, self.D_b,
                                 causal_conv1d_fn, selective_scan_fn)

        xz_s = torch.stack(xz.chunk(self.nslices, dim=-1), dim=-1).flatten(-2)
        out_s = self._run_branch(xz_s, self.conv1d_s, self.x_proj_s, self.dt_proj_s, self.A_s_log, self.D_s,
                                 causal_conv1d_fn, selective_scan_fn)
        out_s = out_s.reshape(batch, self.d_inner, seqlen // self.nslices, self.nslices).permute(0, 1, 3, 2).flatten(-2)

        fused = rearrange(out + out_b.flip([-1]) + out_s, "b d l -> b l d")
        return F.linear(fused, self.out_proj.weight, self.out_proj.bias)


def load_official_segmamba_class():
    """Import verbatim SegMamba class bound to TriOrientatedMamba without mutating mamba_ssm globally."""
    import sys
    import types
    import mamba_ssm

    mod_name = "official_segmamba.segmamba"
    if mod_name in sys.modules:
        return sys.modules[mod_name].SegMamba

    orig_mamba = getattr(mamba_ssm, "Mamba", None)
    mamba_ssm.Mamba = TriOrientatedMamba
    try:
        from official_segmamba import segmamba as seg_mod
        return seg_mod.SegMamba
    finally:
        if orig_mamba is not None:
            mamba_ssm.Mamba = orig_mamba
