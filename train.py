"""Unified trainer for MtS-PeRCNN (Algorithm 1), vanilla PeRCNN, and numerical baselines.

Checkpoint selection uses ONLY the unlabeled training PDE residual (no test-set leakage).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from models import PeRCNN
from pdes import euler_solve, get_pde_spec, make_initial_condition, rel_l2, residual, rk4_solve


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: PeRCNN, u0_f32: torch.Tensor, ref_f32: torch.Tensor, horizons: tuple[int, ...]) -> dict:
    with torch.no_grad():
        pred = model.rollout(u0_f32, max(horizons))
    if not torch.isfinite(pred).all():
        return {f"h{h}": float("nan") for h in horizons} | {"diverged": True}
    return {"diverged": False} | {f"h{h}": rel_l2(pred[: h + 1], ref_f32[: h + 1]) for h in horizons}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", required=True, choices=["1d_ac", "2d_burgers", "2d_lo", "2d_gs", "2d_fn"])
    ap.add_argument("--method", default="mts", choices=["mts", "mts_accum", "vanilla", "numerical"])
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--ic-seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--mts-p", type=int, default=None)
    ap.add_argument("--gs-f", type=float, default=0.04)
    ap.add_argument("--gs-k", type=float, default=0.06)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    spec = get_pde_spec(args.pde, gs_f=args.gs_f, gs_k=args.gs_k)
    n_iters = args.iters if args.iters is not None else spec.default_iters
    lr = args.lr if args.lr is not None else spec.lr
    p_chunk = args.mts_p if args.mts_p is not None else spec.mts_p
    max_h = max(spec.eval_horizons)

    cache_file = Path(args.cache_dir) / f"{spec.name}_ic{args.ic_seed}_f{spec.params.get('f','')}_k{spec.params.get('k','')}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location=device, weights_only=True)
        u0_f64, ref_f64, eu_f64 = blob["u0_f64"].to(device), blob["ref_f64"].to(device), blob["eu_f64"].to(device)
        rk4_time, eu_time = float(blob["rk4_time"]), float(blob["eu_time"])
    else:
        u0_f64 = make_initial_condition(spec, device, ic_seed=args.ic_seed)
        ref_f64, rk4_time = rk4_solve(spec, u0_f64, max_h)
        eu_f64, eu_time = euler_solve(spec, u0_f64, max_h)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "u0_f64": u0_f64.cpu(), "ref_f64": ref_f64.cpu(), "eu_f64": eu_f64.cpu(),
            "rk4_time": rk4_time, "eu_time": eu_time,
        }, cache_file)

    if args.method == "numerical":
        out = {
            "pde": spec.name, "method": "numerical",
            "rk4_time_s": round(rk4_time, 4), "euler_time_s": round(eu_time, 4),
            "euler_err": {f"h{h}": rel_l2(eu_f64[: h + 1], ref_f64[: h + 1]) for h in spec.eval_horizons},
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0

    u0_f32, ref_f32 = u0_f64.to(torch.float32), ref_f64.to(torch.float32)
    set_seed(args.seed)
    model = PeRCNN(spec, hidden_size=args.hidden, kernel_size=args.kernel).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=spec.lr_step, gamma=spec.lr_gamma)

    T = spec.train_steps
    best_res, best_state, best_epoch = float("inf"), None, -1
    opt_steps, diverged = 0, False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for epoch in range(n_iters):
        if args.method in ("mts", "mts_accum"):
            h_cur = u0_f32
            total_loss, n_seen = 0.0, 0
            if args.method == "mts_accum":
                optimizer.zero_grad(set_to_none=True)
            for s in range(0, T, p_chunk):
                cur_p = min(p_chunk, T - s)
                if args.method == "mts":
                    optimizer.zero_grad(set_to_none=True)
                traj_c = model.rollout(h_cur, cur_p)
                res_c = residual(spec, traj_c)
                loss_c = (res_c * res_c).mean()
                if not torch.isfinite(loss_c):
                    diverged = True
                    break
                if args.method == "mts":
                    loss_c.backward()
                    optimizer.step()
                    opt_steps += 1
                else:
                    (loss_c * (cur_p / T)).backward()
                total_loss += loss_c.item() * cur_p
                n_seen += cur_p
                h_cur = traj_c[-1:].detach()
            if diverged:
                break
            if args.method == "mts_accum":
                optimizer.step()
                opt_steps += 1
            res_mse = total_loss / max(1, n_seen)
        else:
            optimizer.zero_grad(set_to_none=True)
            traj = model.rollout(u0_f32, T)
            res = residual(spec, traj)
            loss = (res * res).mean()
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            optimizer.step()
            opt_steps += 1
            res_mse = loss.item()
        scheduler.step()
        if res_mse < best_res:
            best_res, best_epoch, best_state = res_mse, epoch, copy.deepcopy(model.state_dict())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0

    final_err = evaluate(model, u0_f32, ref_f32, spec.eval_horizons)
    if best_state is not None:
        model.load_state_dict(best_state)
        best_err = evaluate(model, u0_f32, ref_f32, spec.eval_horizons)
    else:
        best_err = final_err

    out = {
        "pde": spec.name, "method": args.method, "seed": args.seed,
        "iters": n_iters, "mts_p": p_chunk if "mts" in args.method else None,
        "opt_steps": opt_steps, "wall_time_s": round(wall_s, 3), "peak_vram_mb": round(peak_mb, 1),
        "diverged_train": diverged, "best_epoch": best_epoch, "best_res_mse": best_res,
        "final_err": final_err, "best_res_err": best_err,
    }
    line = json.dumps(out, ensure_ascii=False)
    print(line)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
