"""Checkpoint-compatible Vim-Tiny BiMamba-v2 at 224/384/592 pixels.

Adapted from https://github.com/hustvl/Vim (Apache-2.0), specifically
vim/models_mamba.py and mamba-1p1p1/mamba_ssm/modules/mamba_simple.py.
CUDA uses the official fused no-output-projection inner functions in both directions,
CUDA causal convolution and fused residual Add + RMSNorm. CPU is a reference path.
"""

import math
from functools import partial
from einops import rearrange


import torch
from torch import nn
from torch.nn import functional as F


if hasattr(torch.amp, "custom_fwd"):
    _custom_fwd = partial(torch.amp.custom_fwd, device_type="cuda")
    _custom_bwd = partial(torch.amp.custom_bwd, device_type="cuda")
else:
    _custom_fwd, _custom_bwd = torch.cuda.amp.custom_fwd, torch.cuda.amp.custom_bwd

# Copyright (c) 2023 Tri Dao, Albert Gu. Apache-2.0.
# Official Vim no-output-projection fused autograd function, pinned at
# dd0358ad1e42701f22afbefa0717cc8825cf9f45. Adapted only for modern AMP and
# causal-conv1d's public C++ wrapper functions; topology/parameters unchanged.
class MambaInnerFnNoOutProj(torch.autograd.Function):

    @staticmethod
    @_custom_fwd
    def forward(ctx, xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
                A, B=None, C=None, D=None, delta_bias=None, B_proj_bias=None,
                C_proj_bias=None, delta_softplus=True, checkpoint_lvl=1):
        """
             xz: (batch, dim, seqlen)
        """
        from causal_conv1d.cpp_functions import causal_conv1d_fwd_function
        import selective_scan_cuda
        assert checkpoint_lvl in [0, 1]
        L = xz.shape[-1]
        delta_rank = delta_proj_weight.shape[1]
        d_state = A.shape[-1] * (1 if not A.is_complex() else 2)
        if torch.is_autocast_enabled():
            dtype = (torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype")
                     else torch.get_autocast_gpu_dtype())
            x_proj_weight = x_proj_weight.to(dtype=dtype)
            delta_proj_weight = delta_proj_weight.to(dtype=dtype)
        if xz.stride(-1) != 1:
            xz = xz.contiguous()
        conv1d_weight = rearrange(conv1d_weight, "d 1 w -> d w")
        x, z = xz.chunk(2, dim=1)
        conv1d_bias = conv1d_bias.contiguous() if conv1d_bias is not None else None
        conv1d_out = causal_conv1d_fwd_function(x, conv1d_weight, conv1d_bias,None, None, None, True)
        x_dbl = F.linear(rearrange(conv1d_out, 'b d l -> (b l) d'), x_proj_weight)  # (bl d)
        delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l = L)
        ctx.is_variable_B = B is None
        ctx.is_variable_C = C is None
        ctx.B_proj_bias_is_None = B_proj_bias is None
        ctx.C_proj_bias_is_None = C_proj_bias is None
        if B is None:  # variable B
            B = x_dbl[:, delta_rank:delta_rank + d_state]  # (bl dstate)
            if B_proj_bias is not None:
                B = B + B_proj_bias.to(dtype=B.dtype)
            if not A.is_complex():
                B = rearrange(B, "(b l) dstate -> b 1 dstate l", l=L).contiguous()
            else:
                B = rearrange(B, "(b l) (dstate two) -> b 1 dstate (l two)", l=L, two=2).contiguous()
        else:
            if B.stride(-1) != 1:
                B = B.contiguous()
        if C is None:  # variable C
            C = x_dbl[:, -d_state:]  # (bl dstate)
            if C_proj_bias is not None:
                C = C + C_proj_bias.to(dtype=C.dtype)
            if not A.is_complex():
                C = rearrange(C, "(b l) dstate -> b 1 dstate l", l=L).contiguous()
            else:
                C = rearrange(C, "(b l) (dstate two) -> b 1 dstate (l two)", l=L, two=2).contiguous()
        else:
            if C.stride(-1) != 1:
                C = C.contiguous()
        if D is not None:
            D = D.contiguous()
        out, scan_intermediates, out_z = selective_scan_cuda.fwd(
            conv1d_out, delta, A, B, C, D, z, delta_bias, delta_softplus
        )
        ctx.delta_softplus = delta_softplus
        ctx.checkpoint_lvl = checkpoint_lvl
        if checkpoint_lvl >= 1:  # Will recompute conv1d_out and delta in the backward pass
            conv1d_out, delta = None, None
        ctx.save_for_backward(xz, conv1d_weight, conv1d_bias, x_dbl, x_proj_weight,
                              delta_proj_weight, conv1d_out, delta,
                              A, B, C, D, delta_bias, scan_intermediates, out)
        return out_z

    @staticmethod
    @_custom_bwd
    def backward(ctx, dout):
        from causal_conv1d.cpp_functions import causal_conv1d_fwd_function, causal_conv1d_bwd_function
        import selective_scan_cuda
        (xz, conv1d_weight, conv1d_bias, x_dbl, x_proj_weight, delta_proj_weight,
         conv1d_out, delta, A, B, C, D, delta_bias, scan_intermediates, out) = ctx.saved_tensors
        L = xz.shape[-1]
        delta_rank = delta_proj_weight.shape[1]
        d_state = A.shape[-1] * (1 if not A.is_complex() else 2)
        x, z = xz.chunk(2, dim=1)
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        if ctx.checkpoint_lvl == 1:
            conv1d_out = causal_conv1d_fwd_function(x, conv1d_weight, conv1d_bias,None, None, None, True)
            delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(),
                              "d (b l) -> b d l", l = L)
        dxz = torch.empty_like(xz)  # (batch, dim, seqlen)
        dx, dz = dxz.chunk(2, dim=1)
        dconv1d_out, ddelta, dA, dB, dC, dD, ddelta_bias, dz, out_z = selective_scan_cuda.bwd(
            conv1d_out, delta, A, B, C, D, z, delta_bias, dout, scan_intermediates, out, dz,
            ctx.delta_softplus,
            True  # option to recompute out_z
        )
        dD = dD if D is not None else None
        dx_dbl = torch.empty_like(x_dbl)
        dB_proj_bias = None
        if ctx.is_variable_B:
            if not A.is_complex():
                dB = rearrange(dB, "b 1 dstate l -> (b l) dstate").contiguous()
            else:
                dB = rearrange(dB, "b 1 dstate (l two) -> (b l) (dstate two)", two=2).contiguous()
            dB_proj_bias = dB.sum(0) if not ctx.B_proj_bias_is_None else None
            dx_dbl[:, delta_rank:delta_rank + d_state] = dB  # (bl d)
            dB = None
        dC_proj_bias = None
        if ctx.is_variable_C:
            if not A.is_complex():
                dC = rearrange(dC, "b 1 dstate l -> (b l) dstate").contiguous()
            else:
                dC = rearrange(dC, "b 1 dstate (l two) -> (b l) (dstate two)", two=2).contiguous()
            dC_proj_bias = dC.sum(0) if not ctx.C_proj_bias_is_None else None
            dx_dbl[:, -d_state:] = dC  # (bl d)
            dC = None
        ddelta = rearrange(ddelta, "b d l -> d (b l)")
        ddelta_proj_weight = torch.einsum("dB,Br->dr", ddelta, x_dbl[:, :delta_rank])
        dx_dbl[:, :delta_rank] = torch.einsum("dB,dr->Br", ddelta, delta_proj_weight)
        dconv1d_out = rearrange(dconv1d_out, "b d l -> d (b l)")
        dx_proj_weight = torch.einsum("Br,Bd->rd", dx_dbl, rearrange(conv1d_out, "b d l -> (b l) d"))
        dconv1d_out = torch.addmm(dconv1d_out, x_proj_weight.t(), dx_dbl.t(), out=dconv1d_out)
        dconv1d_out = rearrange(dconv1d_out, "d (b l) -> b d l", b=x.shape[0], l=x.shape[-1])
        dx, dconv1d_weight, dconv1d_bias, *_ = causal_conv1d_bwd_function(
            x, conv1d_weight, conv1d_bias, dconv1d_out, None, None, None, dx, False, True
        )
        dconv1d_bias = dconv1d_bias if conv1d_bias is not None else None
        dconv1d_weight = rearrange(dconv1d_weight, "d w -> d 1 w")
        return (dxz, dconv1d_weight, dconv1d_bias, dx_proj_weight, ddelta_proj_weight,
                dA, dB, dC, dD,
                ddelta_bias if delta_bias is not None else None,
                dB_proj_bias, dC_proj_bias, None)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (value.to(x.dtype) * self.weight).to(x.dtype)


def _scan(u, z, conv, x_proj, dt_proj, A_log, D):
    length = u.shape[-1]
    u = F.silu(conv(u)[..., :length])
    projection = x_proj(u.transpose(1, 2))
    rank = dt_proj.in_features
    state = A_log.shape[1]
    dt, B, C = torch.split(projection, (rank, state, state), dim=-1)
    dt = F.linear(dt, dt_proj.weight).transpose(1, 2).contiguous()
    B = B.transpose(1, 2).contiguous()
    C = C.transpose(1, 2).contiguous()
    A = -torch.exp(A_log.float())
    if u.is_cuda:
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        except ImportError as error:
            raise ImportError("Vim on CUDA requires mamba-ssm; run python setup.py") from error
        return selective_scan_fn(u, dt, A, B, C, D.float(), z=z,
                                 delta_bias=dt_proj.bias.float(), delta_softplus=True)
    # Differentiable CPU reference for correctness checks.
    step = F.softplus(dt.float() + dt_proj.bias.float()[None, :, None])
    memory = torch.zeros(u.shape[0], u.shape[1], state, device=u.device)
    output = []
    for index in range(length):
        scale = step[:, :, index]
        memory = (torch.exp(scale[..., None] * A[None]) * memory
                  + scale[..., None] * B[:, None, :, index] * u[:, :, index, None])
        value = (memory * C[:, None, :, index]).sum(-1) + D[None] * u[:, :, index]
        output.append(value * F.silu(z[:, :, index]))
    return torch.stack(output, dim=-1).to(u.dtype)


class BiMambaV2(nn.Module):
    def __init__(self, dim=192, d_state=16, d_conv=4, expand=2):
        super().__init__()
        inner = dim * expand
        rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, inner * 2, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, d_conv, padding=d_conv - 1,
                                groups=inner, bias=True)
        self.x_proj = nn.Linear(inner, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, inner, bias=True)
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.A_b_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(inner, 1))
        self.conv1d_b = nn.Conv1d(inner, inner, d_conv, padding=d_conv - 1,
                                  groups=inner, bias=True)
        self.x_proj_b = nn.Linear(inner, rank + 2 * d_state, bias=False)
        self.dt_proj_b = nn.Linear(rank, inner, bias=True)
        self.D_b = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x):
        # Official layout: sequence is contiguous for convolution/selective scan.
        batch, length, dim = x.shape
        xz = (self.in_proj.weight @ x.reshape(batch * length, dim).t()).reshape(
            -1, batch, length).permute(1, 0, 2)
        if x.is_cuda:
            forward = MambaInnerFnNoOutProj.apply(
                xz, self.conv1d.weight, self.conv1d.bias, self.x_proj.weight,
                self.dt_proj.weight, -self.A_log.float().exp(), None, None,
                self.D.float(), self.dt_proj.bias.float(), None, None, True)
            backward = MambaInnerFnNoOutProj.apply(
                xz.flip(-1), self.conv1d_b.weight, self.conv1d_b.bias,
                self.x_proj_b.weight, self.dt_proj_b.weight, -self.A_b_log.float().exp(),
                None, None, self.D_b.float(), self.dt_proj_b.bias.float(), None, None, True)
            return F.linear(((forward + backward.flip(-1)) * 0.5).transpose(1, 2),
                            self.out_proj.weight)
        u, z = xz.chunk(2, dim=1)
        forward = _scan(u, z, self.conv1d, self.x_proj, self.dt_proj,
                        self.A_log, self.D)
        backward = _scan(u.flip(-1), z.flip(-1), self.conv1d_b, self.x_proj_b,
                         self.dt_proj_b, self.A_b_log, self.D_b).flip(-1)
        return self.out_proj(((forward + backward) * 0.5).transpose(1, 2))


def _drop_path(x, probability, training):
    if probability == 0 or not training:
        return x
    keep = 1 - probability
    mask = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1),
                      dtype=x.dtype, device=x.device) < keep
    return x * mask / keep


class Block(nn.Module):
    def __init__(self, dim, drop_path):
        super().__init__()
        self.mixer = BiMambaV2(dim)
        self.norm = RMSNorm(dim)
        self.drop_probability = drop_path

    def forward(self, hidden, residual):
        if hidden.is_cuda:
            from mamba_ssm.ops.triton.layer_norm import rms_norm_fn
            hidden, residual = rms_norm_fn(
                hidden if residual is None else _drop_path(hidden, self.drop_probability, self.training),
                self.norm.weight, None, residual=residual, eps=self.norm.eps,
                prenorm=True, residual_in_fp32=True)
            return self.mixer(hidden), residual
        residual = hidden if residual is None else residual + _drop_path(
            hidden, self.drop_probability, self.training)
        hidden = self.mixer(self.norm(residual.to(self.norm.weight.dtype)))
        return hidden, residual.float()


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, 16, stride=16)
        self.norm = nn.Identity()

    def forward(self, x):
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class Vim(nn.Module):
    """Official 24-layer Vim-Tiny topology with an AID classification head."""

    def __init__(self, image_size=224, num_classes=30):
        super().__init__()
        if image_size not in (224, 384, 592):
            raise ValueError("Supported resolutions: 224, 384, 592")
        dim, depth, tokens = 192, 24, (image_size // 16)**2 + 1
        self.image_size = image_size
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens, dim))
        self.pos_drop = nn.Dropout(0.0)
        rates = torch.linspace(0, 0.1, depth).tolist()
        self.layers = nn.ModuleList(Block(dim, ([0.0] + rates[:-1])[i])
                                    for i in range(depth))
        self.norm_f = RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected [B, 3, {self.image_size}, {self.image_size}] images")
        x = self.patch_embed(x)
        index = x.shape[1] // 2
        x = torch.cat((x[:, :index], self.cls_token.expand(x.shape[0], -1, -1),
                       x[:, index:]), dim=1)
        hidden, residual = self.pos_drop(x + self.pos_embed), None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual)
        if hidden.is_cuda:
            from mamba_ssm.ops.triton.layer_norm import rms_norm_fn
            hidden = rms_norm_fn(_drop_path(hidden, 0.1, self.training),
                                 self.norm_f.weight, None, residual=residual,
                                 eps=self.norm_f.eps, prenorm=False, residual_in_fp32=True)
        else:
            hidden = self.norm_f((residual + _drop_path(hidden, 0.1, self.training))
                                 .to(self.norm_f.weight.dtype))
        return self.head(hidden[:, index])
