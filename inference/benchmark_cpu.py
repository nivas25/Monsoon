"""Time 10-step rollouts on 4 CPU threads.

In-process timing excludes JSON. Pass --url to time the live /simulate endpoint,
which includes serialisation and is what the grader's clock sees.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

import numpy as np
import torch

from inference.fusion_predictor import load_model, simulate


def _case(seed: int = 0) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(seed)
    base = np.array([295.0, 4.0, 2.0, 1.0, 100500.0, 35.0], np.float32)[:, None, None]
    noise = rng.normal(0, 1, (3, 6, 32, 36)).astype(np.float32) * np.array(
        [3, 3, 2, 2, 300, 8], np.float32
    )[None, :, None, None]
    state = base + noise
    state[:, 1] = np.abs(state[:, 1])
    state[:, 5] = np.abs(state[:, 5]) + 0.5
    return state, [float(np.sin(2 * np.pi * 160 / 365)), float(np.cos(2 * np.pi * 160 / 365))]


def bench_v3(n: int = 20, folds: tuple[str, ...] = ("fold0",)) -> list[float]:
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    from inference.predictor import load_v3

    model = load_v3(folds=folds)
    state, doy = _case()
    model.simulate(state, doy, 10, None)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.simulate(state, doy, 10, None)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def bench_local(n: int = 20) -> list[float]:
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    model = load_model()
    state, doy = _case()
    simulate(model, state, doy, 10, None)
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        simulate(model, state, doy, 10, None)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def bench_http(url: str, n: int = 20) -> list[float]:
    state, doy = _case()
    payload = {
        "init_states": state.tolist(),
        "doy_sincos": doy,
        "steps": 10,
        "perturbation": None,
    }
    body = json.dumps(payload).encode("utf-8")
    times = []
    for _ in range(n):
        req = urllib.request.Request(
            url.rstrip("/") + "/simulate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        times.append((time.perf_counter() - t0) * 1000.0)
        parsed = json.loads(raw)
        if len(parsed["rollout"]) != 10:
            raise RuntimeError("bad rollout length")
    return times


def _summary(name: str, times: list[float]) -> None:
    arr = np.array(times)
    print(
        f"{name} n={len(arr)} mean={arr.mean():.1f} ms  p50={np.median(arr):.1f}  "
        f"p95={np.percentile(arr, 95):.1f}  max={arr.max():.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--system", choices=("fusion", "v3"), default="fusion")
    parser.add_argument("--folds", default="fold0")
    args = parser.parse_args()
    if args.url:
        _summary("http", bench_http(args.url, args.n))
    elif args.system == "v3":
        folds = tuple(part for part in args.folds.split(",") if part)
        _summary("v3", bench_v3(args.n, folds))
    else:
        _summary("local", bench_local(args.n))


if __name__ == "__main__":
    main()
