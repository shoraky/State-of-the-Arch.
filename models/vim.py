"""Checkpoint-compatible Vim-Tiny BiMamba-v2 for 224-pixel images.

Adapted from https://github.com/hustvl/Vim (Apache-2.0), specifically
vim/models_mamba.py and mamba-1p1p1/mamba_ssm/modules/mamba_simple.py.
The stock mamba-ssm selective-scan kernel replaces the authors' fused v2
inner kernel; scan order and parameters are preserved.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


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
        xz = self.in_proj(x).transpose(1, 2)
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
        if image_size != 224:
            raise ValueError("Vim-Tiny pretrained checkpoint requires 224x224 input")
        dim, depth, tokens = 192, 24, 197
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
            raise ValueError("Expected [B, 3, 224, 224] images")
        x = self.patch_embed(x)
        index = x.shape[1] // 2
        x = torch.cat((x[:, :index], self.cls_token.expand(x.shape[0], -1, -1),
                       x[:, index:]), dim=1)
        hidden, residual = self.pos_drop(x + self.pos_embed), None
        for layer in self.layers:
            hidden, residual = layer(hidden, residual)
        hidden = self.norm_f((residual + _drop_path(hidden, 0.1, self.training))
                             .to(self.norm_f.weight.dtype))
        return self.head(hidden[:, index])
