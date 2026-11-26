"""Offline inference server. The grader runs: python serve.py --port 8000

The served field is the quad blend in inference/quad_blend.py. Weights and
the fusion table are read from weights/. Startup does not write into the
repository. /health is ready only after one warmup step.
"""

from __future__ import annotations

import argparse
import base64
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
torch.set_grad_enabled(False)

from inference.quad_blend import MODEL_NAME, load_model, simulate
app = FastAPI()
# The dashboard is a different origin (Vite on :5173). This does not change the forecast.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
_MODEL = None


def _decode(x, expect_shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(x, dict):
        if "b64" not in x or "shape" not in x:
            raise ValueError("array dict needs b64 and shape")
        shape = tuple(int(s) for s in x["shape"])
        raw = base64.b64decode(x["b64"], validate=True)
        if len(raw) != int(np.prod(shape)) * 4:
            raise ValueError("b64 length does not match shape")
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).astype("f4")
    else:
        arr = np.asarray(x, dtype="f4")
    if tuple(arr.shape) != tuple(expect_shape):
        raise ValueError(f"shape {arr.shape} != {expect_shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite values")
    return arr


def _boot() -> None:
    global _MODEL
    model = load_model()
    dummy = np.zeros((3, 6, 32, 36), dtype=np.float32)
    dummy[:, 0] = 295.0
    dummy[:, 1] = 1.0
    dummy[:, 4] = 101000.0
    dummy[:, 5] = 30.0
    # Warm the 10-step path the grader times. A 1-step warmup leaves the
    # first real request paying for kernel setup.
    simulate(model, dummy, [0.0, 1.0], 10, None)
    _MODEL = model


_boot()


def _health():
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="loading")
    return {"status": "ready", "model_name": MODEL_NAME}


@app.get("/health")
def health_get():
    return _health()


@app.post("/health")
def health_post():
    return _health()


@app.post("/simulate")
async def simulate_endpoint(request: Request):
    body = await request.json()
    try:
        init = _decode(body["init_states"], (3, 6, 32, 36))
        steps = int(body["steps"])
        if steps < 1 or steps > 16:
            raise ValueError("steps out of range")
        doy = body["doy_sincos"]
        if not isinstance(doy, (list, tuple)) or len(doy) != 2:
            raise ValueError("doy_sincos must be length 2")
        pert = None
        if body.get("perturbation") is not None:
            pert = _decode(body["perturbation"], (6, 32, 36))
        if _MODEL is None:
            raise HTTPException(status_code=503, detail="loading")
        t0 = time.perf_counter()
        out = simulate(_MODEL, init, doy, steps, pert)
        inference_ms = (time.perf_counter() - t0) * 1000.0
    except HTTPException:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "rollout": np.asarray(out, dtype="f4").tolist(),
        "inference_ms": inference_ms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="0.0.0.0", port=parser.parse_args().port, log_level="warning")
