"""Exact PDE definitions, periodic finite-difference stencils, and float64 RK4 reference solvers.

Benchmarks covered (matching MtS-PeRCNN, ICONIP 2024):
  - 1d_ac:      1D Allen-Cahn
  - 2d_burgers: 2D coupled Burgers (periodic BC, GRF IC)
  - 2d_lo:      2D lambda-omega reaction-diffusion
  - 2d_gs:      2D Gray-Scott reaction-diffusion (default F=0.04, k=0.06; configurable via CLI)
  - 2d_fn:      2D FitzHugh-Nagumo reaction-diffusion
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

LAPL_1D = torch.tensor([[[-1.0 / 12, 4.0 / 3, -5.0 / 2, 4.0 / 3, -1.0 / 12]]])
D1_2D_X = torch.tensor([[[
    [0.0, 0.0, 1.0 / 12, 0.0, 0.0],
    [0.0, 0.0, -8.0 / 12, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 8.0 / 12, 0.0, 0.0],
    [0.0, 0.0, -1.0 / 12, 0.0, 0.0],
]]])
D1_2D_Y = torch.tensor([[[
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0 / 12, -8.0 / 12, 0.0, 8.0 / 12, -1.0 / 12],
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0],
]]])
LAPL_2D = torch.tensor([[[
    [0.0, 0.0, -1.0 / 12, 0.0, 0.0],
    [0.0, 0.0, 4.0 / 3, 0.0, 0.0],
    [-1.0 / 12, 4.0 / 3, -5.0, 4.0 / 3, -1.0 / 12],
    [0.0, 0.0, 4.0 / 3, 0.0, 0.0],
    [0.0, 0.0, -1.0 / 12, 0.0, 0.0],
]]])

_KERNEL_CACHE: dict[tuple, tuple] = {}


def _get_kernels(device: torch.device, dtype: torch.dtype, dx: float, dy: float):
    key = (device, dtype, dx, dy)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    val = (
        LAPL_1D.to(device=device, dtype=dtype) / (dx * dx),
        D1_2D_X.to(device=device, dtype=dtype) / dx,
        D1_2D_Y.to(device=device, dtype=dtype) / dy,
        LAPL_2D.to(device=device, dtype=dtype) / (dx * dy),
    )
    _KERNEL_CACHE[key] = val
    return val


def pad_periodic(x: torch.Tensor, pad: int = 2) -> torch.Tensor:
    if x.ndim == 3:
        return F.pad(x, (pad, pad), mode="circular")
    if x.ndim == 4:
        return F.pad(x, (pad, pad, pad, pad), mode="circular")
    raise ValueError(f"Expected 3D or 4D tensor, got {x.shape}")


def dxx_1d(u: torch.Tensor, dx: float) -> torch.Tensor:
    k = _get_kernels(u.device, u.dtype, dx, 1.0)[0]
    return F.conv1d(pad_periodic(u, 2), k)


def d_2d(u: torch.Tensor, dx: float, dy: float):
    p = pad_periodic(u, 2)
    _, kx, ky, kl = _get_kernels(u.device, u.dtype, dx, dy)
    return F.conv2d(p, kx), F.conv2d(p, ky), F.conv2d(p, kl)


def lapl_2d(u: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    kl = _get_kernels(u.device, u.dtype, dx, dy)[3]
    return F.conv2d(pad_periodic(u, 2), kl)


@dataclass(frozen=True)
class PDESpec:
    name: str
    dim: int
    channels: int
    nx: int
    ny: int
    dx: float
    dy: float
    dt: float
    ref_substeps: int
    train_steps: int
    eval_horizons: tuple[int, ...]
    lr: float
    lr_step: int
    lr_gamma: float
    default_iters: int
    mts_p: int
    diff_upper: float | None
    use_sigmoid_diff: bool
    has_diff_term: bool
    init_diff: float
    params: dict


def get_pde_spec(name: str, gs_f: float = 0.04, gs_k: float = 0.06) -> PDESpec:
    if name == "1d_ac":
        return PDESpec(
            name="1d_ac", dim=1, channels=1, nx=512, ny=1,
            dx=2.0 / 512, dy=1.0, dt=0.005, ref_substeps=50,
            train_steps=200, eval_horizons=(50, 100, 150, 200),
            lr=2e-3, lr_step=250, lr_gamma=0.96, default_iters=250,
            mts_p=4, diff_upper=None, use_sigmoid_diff=False, has_diff_term=False,
            init_diff=0.0, params={"eps": 1e-4},
        )
    if name == "2d_burgers":
        return PDESpec(
            name="2d_burgers", dim=2, channels=2, nx=128, ny=128,
            dx=1.0 / 128, dy=1.0 / 128, dt=0.001, ref_substeps=20,
            train_steps=400, eval_horizons=(400, 800, 1200),
            lr=2e-3, lr_step=100, lr_gamma=0.96, default_iters=150,
            mts_p=5, diff_upper=0.0108, use_sigmoid_diff=True, has_diff_term=True,
            init_diff=0.0, params={"nu": 0.005},
        )
    if name == "2d_lo":
        return PDESpec(
            name="2d_lo", dim=2, channels=2, nx=100, ny=100,
            dx=0.2, dy=0.2, dt=0.0125, ref_substeps=10,
            train_steps=400, eval_horizons=(400, 800),
            lr=2e-3, lr_step=100, lr_gamma=0.96, default_iters=150,
            mts_p=4, diff_upper=None, use_sigmoid_diff=False, has_diff_term=True,
            init_diff=0.2, params={"mu": 0.1, "beta": 1.0},
        )
    if name == "2d_gs":
        return PDESpec(
            name="2d_gs", dim=2, channels=2, nx=100, ny=100,
            dx=0.01, dy=0.01, dt=0.5, ref_substeps=5,
            train_steps=400, eval_horizons=(400, 800, 1600),
            lr=1e-3, lr_step=200, lr_gamma=0.985, default_iters=250,
            mts_p=4, diff_upper=3.89e-5, use_sigmoid_diff=True, has_diff_term=True,
            init_diff=0.0, params={"du": 2e-5, "dv": 5e-6, "f": gs_f, "k": gs_k},
        )
    if name == "2d_fn":
        return PDESpec(
            name="2d_fn", dim=2, channels=2, nx=128, ny=128,
            dx=1.0, dy=1.0, dt=0.002, ref_substeps=4,
            train_steps=1500, eval_horizons=(1500, 2250, 3000),
            lr=1e-3, lr_step=250, lr_gamma=0.96, default_iters=25,
            mts_p=5, diff_upper=None, use_sigmoid_diff=False, has_diff_term=True,
            init_diff=5.0, params={"mu_u": 1.0, "mu_v": 10.0, "alpha": 0.01, "beta": 0.25},
        )
    raise ValueError(f"Unknown PDE: {name}")


def rhs(spec: PDESpec, state: torch.Tensor) -> torch.Tensor:
    p = spec.params
    if spec.name == "1d_ac":
        u = state[:, 0:1]
        return p["eps"] * dxx_1d(u, spec.dx) - 5.0 * u * (u * u - 1.0)
    if spec.name == "2d_burgers":
        u, v = state[:, 0:1], state[:, 1:2]
        ux, uy, ul = d_2d(u, spec.dx, spec.dy)
        vx, vy, vl = d_2d(v, spec.dx, spec.dy)
        return torch.cat((p["nu"] * ul - (u * ux + v * uy), p["nu"] * vl - (u * vx + v * vy)), dim=1)
    if spec.name == "2d_lo":
        u, v = state[:, 0:1], state[:, 1:2]
        ul = lapl_2d(u, spec.dx, spec.dy)
        vl = lapl_2d(v, spec.dx, spec.dy)
        r2 = u * u + v * v
        return torch.cat((
            p["mu"] * ul + (1.0 - r2) * u + p["beta"] * r2 * v,
            p["mu"] * vl - p["beta"] * r2 * u + (1.0 - r2) * v,
        ), dim=1)
    if spec.name == "2d_gs":
        u, v = state[:, 0:1], state[:, 1:2]
        ul = lapl_2d(u, spec.dx, spec.dy)
        vl = lapl_2d(v, spec.dx, spec.dy)
        uv2 = u * (v * v)
        return torch.cat((
            p["du"] * ul - uv2 + p["f"] * (1.0 - u),
            p["dv"] * vl + uv2 - (p["f"] + p["k"]) * v,
        ), dim=1)
    if spec.name == "2d_fn":
        u, v = state[:, 0:1], state[:, 1:2]
        ul = lapl_2d(u, spec.dx, spec.dy)
        vl = lapl_2d(v, spec.dx, spec.dy)
        return torch.cat((
            p["mu_u"] * ul + u - u * u * u - v + p["alpha"],
            p["mu_v"] * vl + p["beta"] * (u - v),
        ), dim=1)
    raise ValueError(spec.name)


def make_initial_condition(spec: PDESpec, device: torch.device, ic_seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(ic_seed)
    if spec.name == "1d_ac":
        x = torch.linspace(-1.0, 1.0, spec.nx + 1, dtype=torch.float64)[:-1]
        return (x * x * torch.cos(math.pi * x)).view(1, 1, spec.nx).to(device)
    if spec.name == "2d_burgers":
        n = spec.nx
        k = torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64) * (2.0 * math.pi)
        kx, ky = torch.meshgrid(k, k, indexing="ij")
        scale = math.sqrt(625.0) * (kx * kx + ky * ky + 25.0).pow(-1.0)
        scale[0, 0] = 0.0
        uv = []
        for _ in range(2):
            re = torch.randn((n, n), generator=g, dtype=torch.float64)
            im = torch.randn((n, n), generator=g, dtype=torch.float64)
            field = torch.fft.ifft2(scale * (re + 1j * im) * (n * n)).real
            field = field / (field.std() + 1e-12) * 0.5
            uv.append(field)
        return torch.stack(uv, dim=0).unsqueeze(0).to(device)
    if spec.name == "2d_lo":
        n = spec.nx
        coords = torch.linspace(-10.0, 10.0, n + 1, dtype=torch.float64)[:-1]
        xx, yy = torch.meshgrid(coords, coords, indexing="ij")
        r = torch.sqrt(xx * xx + yy * yy) + 1e-12
        theta = torch.atan2(yy, xx)
        env = torch.tanh(r) * torch.exp(-((r / 9.5) ** 8))
        return torch.stack((env * torch.cos(theta - r), env * torch.sin(theta - r)), dim=0).unsqueeze(0).to(device)
    if spec.name == "2d_gs":
        n = spec.nx
        u0 = torch.ones((n, n), dtype=torch.float64)
        v0 = torch.zeros((n, n), dtype=torch.float64)
        c, r = n // 2, 10
        u0[c - r : c + r, c - r : c + r] = 0.5
        v0[c - r : c + r, c - r : c + r] = 0.25
        noise = 0.02 * torch.rand((2 * r, 2 * r), generator=g, dtype=torch.float64)
        u0[c - r : c + r, c - r : c + r] += noise
        v0[c - r : c + r, c - r : c + r] += noise
        return torch.stack((u0, v0), dim=0).unsqueeze(0).to(device)
    if spec.name == "2d_fn":
        n = spec.nx
        s = torch.linspace(0.0, 2.0 * math.pi, n + 1, dtype=torch.float64)[:-1]
        xx, yy = torch.meshgrid(s, s, indexing="ij")
        u0 = 0.5 * torch.sin(xx) * torch.cos(yy) + 0.25 * torch.cos(2.0 * xx - yy)
        v0 = 0.5 * torch.cos(xx) * torch.sin(yy) - 0.15 * torch.sin(xx + 2.0 * yy)
        return torch.stack((u0, v0), dim=0).unsqueeze(0).to(device)
    raise ValueError(spec.name)


@torch.no_grad()
def rk4_solve(spec: PDESpec, u0: torch.Tensor, total_steps: int):
    dt_sub = spec.dt / spec.ref_substeps
    u = u0.clone()
    traj = [u[0].clone()]
    if u.is_cuda:
        torch.cuda.synchronize(u.device)
    t0 = time.perf_counter()
    for _ in range(total_steps):
        for _ in range(spec.ref_substeps):
            k1 = rhs(spec, u)
            k2 = rhs(spec, u + 0.5 * dt_sub * k1)
            k3 = rhs(spec, u + 0.5 * dt_sub * k2)
            k4 = rhs(spec, u + dt_sub * k3)
            u = u + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj.append(u[0].clone())
    if u.is_cuda:
        torch.cuda.synchronize(u.device)
    return torch.stack(traj, dim=0), time.perf_counter() - t0


@torch.no_grad()
def euler_solve(spec: PDESpec, u0: torch.Tensor, total_steps: int):
    u = u0.clone()
    traj = [u[0].clone()]
    if u.is_cuda:
        torch.cuda.synchronize(u.device)
    t0 = time.perf_counter()
    for _ in range(total_steps):
        u = u + spec.dt * rhs(spec, u)
        traj.append(u[0].clone())
    if u.is_cuda:
        torch.cuda.synchronize(u.device)
    return torch.stack(traj, dim=0), time.perf_counter() - t0


def residual(spec: PDESpec, traj: torch.Tensor) -> torch.Tensor:
    u_curr, u_next = traj[:-1], traj[1:]
    return (u_next - u_curr) / spec.dt - rhs(spec, u_curr)


def rel_l2(pred: torch.Tensor, ref: torch.Tensor) -> float:
    denom = torch.norm(ref.reshape(-1)).item()
    return float("nan") if denom == 0.0 else (torch.norm((pred - ref).reshape(-1)) / denom).item()
