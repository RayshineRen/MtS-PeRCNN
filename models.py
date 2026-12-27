"""PeRCNN architectures (1D and 2D) with independent diffusion parameters and symmetric periodic padding."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from pdes import LAPL_2D, PDESpec, pad_periodic


def _init_conv(conv: nn.Conv1d | nn.Conv2d, c: float = 0.5) -> None:
    bound = c * math.sqrt(1.0 / max(1, conv.weight.shape[:-1].numel()))
    conv.weight.data.uniform_(-bound, bound)
    if conv.bias is not None:
        conv.bias.data.fill_(0.0)


class PiBlock1D(nn.Module):
    def __init__(self, spec: PDESpec, hidden_size: int = 8, kernel_size: int = 5):
        super().__init__()
        self.spec = spec
        self.pad = kernel_size // 2
        self.w1 = nn.Conv1d(1, hidden_size, kernel_size, padding=0, bias=True)
        self.w2 = nn.Conv1d(1, hidden_size, kernel_size, padding=0, bias=True)
        self.w3 = nn.Conv1d(1, hidden_size, kernel_size, padding=0, bias=True)
        self.w_out = nn.Conv1d(hidden_size, 1, 1, padding=0, bias=True)
        for m in (self.w1, self.w2, self.w3, self.w_out):
            _init_conv(m)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hp = pad_periodic(h, self.pad)
        return h + self.spec.dt * self.w_out(self.w1(hp) * self.w2(hp) * self.w3(hp))


class PiBlock2D(nn.Module):
    def __init__(self, spec: PDESpec, hidden_size: int = 8, kernel_size: int = 5):
        super().__init__()
        self.spec = spec
        self.pad = kernel_size // 2
        if spec.has_diff_term:
            init_val = 0.0 if spec.use_sigmoid_diff else spec.init_diff
            self.ca = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
            self.cb = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
            self.register_buffer("lap_kernel", LAPL_2D.to(torch.float32) / (spec.dx * spec.dy))

        self.wh1_u = nn.Conv2d(2, hidden_size, kernel_size, padding=0, bias=True)
        self.wh2_u = nn.Conv2d(2, hidden_size, kernel_size, padding=0, bias=True)
        self.wh3_u = nn.Conv2d(2, hidden_size, kernel_size, padding=0, bias=True)
        self.wout_u = nn.Conv2d(hidden_size, 1, 1, padding=0, bias=True)

        self.wh1_v = nn.Conv2d(2, hidden_size, kernel_size, padding=0, bias=True)
        self.wh2_v = nn.Conv2d(2, hidden_size, kernel_size, padding=0, bias=True)
        self.wh3_v = nn.Conv2d(2, hidden_size, kernel_size, padding=0, bias=True)
        self.wout_v = nn.Conv2d(hidden_size, 1, 1, padding=0, bias=True)

        for m in (
            self.wh1_u, self.wh2_u, self.wh3_u, self.wout_u,
            self.wh1_v, self.wh2_v, self.wh3_v, self.wout_v,
        ):
            _init_conv(m)

    def _diff_coeff(self, param: nn.Parameter) -> torch.Tensor:
        return self.spec.diff_upper * torch.sigmoid(param) if self.spec.use_sigmoid_diff else param

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hp = pad_periodic(h, self.pad)
        u_nl = self.wout_u(self.wh1_u(hp) * self.wh2_u(hp) * self.wh3_u(hp))
        v_nl = self.wout_v(self.wh1_v(hp) * self.wh2_v(hp) * self.wh3_v(hp))
        if self.spec.has_diff_term:
            hp_lap = pad_periodic(h, 2)
            u_res = self._diff_coeff(self.ca) * F.conv2d(hp_lap[:, 0:1], self.lap_kernel) + u_nl
            v_res = self._diff_coeff(self.cb) * F.conv2d(hp_lap[:, 1:2], self.lap_kernel) + v_nl
        else:
            u_res, v_res = u_nl, v_nl
        return torch.cat((h[:, 0:1] + self.spec.dt * u_res, h[:, 1:2] + self.spec.dt * v_res), dim=1)


class PeRCNN(nn.Module):
    def __init__(self, spec: PDESpec, hidden_size: int = 8, kernel_size: int = 5):
        super().__init__()
        self.spec = spec
        self.block = PiBlock1D(spec, hidden_size, kernel_size) if spec.dim == 1 else PiBlock2D(spec, hidden_size, kernel_size)

    def rollout(self, u0: torch.Tensor, steps: int) -> torch.Tensor:
        h = u0
        out = [h]
        for _ in range(steps):
            h = self.block(h)
            out.append(h)
        return torch.cat(out, dim=0)
