"""Moebius 单次推理跑分 + rel_pos gather 缓存的 A/B 与位精确守卫。

本地跑，**不进 CI、不进 fast suite**：

    HF_HUB_OFFLINE=1 python benchmarks/run.py -k moebius

权重不存在 / 无 CUDA 时自动 skip。所有计时用 torch.cuda.synchronize 包住
perf_counter；每轮都同步，避免拿到 kernel 入队时间。

A/B 做法（同进程、同一份权重、同一 seed）：
- `moebius.forward`        ：当前实现（含 rel_pos 缓存优化）。
- `moebius.forward.nocache`：把 `MultiQueryCrossLambda.forward` 换成每次调用前
                              清掉 `_cached_rel_pos_emb` 的版本，强制每步重做
                              `rel_pos_emb[n, m]` 的 H2D gather，模拟优化前。
两者都在完整 `forward` 里跑；`moebius.exactness` 登记最终 uint8 的逐像素
最大差与不一致像素数，作为位精确守卫（必须 0）。
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from PIL import Image

from harness import add_extra, measure, record
from iopaint.model.moebius import Moebius
from iopaint.model.moebius.layers.lambda_attn.vanilla_lambda import (
    MultiQueryCrossLambda,
)
from iopaint.schema import InpaintRequest

pytestmark = [pytest.mark.bench, pytest.mark.slow]

WARMUP = 1
RUNS = 5
GPU_ENV = "IOPAINT_BENCH_GPU"
TEST_DIR = "/home/dontknowhy/IOPaint/iopaint/tests"


def _bench_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Moebius benchmark")
    index = int(os.environ.get(GPU_ENV, "0"))
    if index >= torch.cuda.device_count():
        pytest.fail(
            f"{GPU_ENV}={index} but only {torch.cuda.device_count()} CUDA device(s) visible"
        )
    return torch.device(f"cuda:{index}")


def _device_label(device: torch.device) -> str:
    props = torch.cuda.get_device_properties(device)
    return (
        f"{props.name} cuda:{device.index} "
        f"{props.total_memory / 2**20:.0f}MiB sm_{props.major}{props.minor}"
    )


@pytest.fixture(scope="module")
def bench_device() -> torch.device:
    return _bench_device()


@pytest.fixture(scope="module")
def moebius(bench_device: torch.device):
    if not Moebius.is_downloaded():
        pytest.skip("Moebius weights are not downloaded")
    model = Moebius(device=bench_device)
    model.init_model(bench_device)
    return model


@pytest.fixture(scope="module")
def probe():
    image = np.array(Image.open(f"{TEST_DIR}/overture-creations-5sI6fQgYIuo.png").convert("RGB"))
    mask = np.array(Image.open(f"{TEST_DIR}/overture-creations-5sI6fQgYIuo_mask.png").convert("RGB"))
    return image, mask, InpaintRequest(sd_seed=42)


def _make_nocache_forward(original):
    """每次 cross-attn forward 前清掉缓存，等价于优化前每步重做 gather。"""
    def nocache_forward(self, x, hidden_states):
        self._cached_rel_pos_emb = None
        return original(self, x, hidden_states)
    return nocache_forward


def test_moebius_latency(bench_device, moebius, probe) -> None:
    image, mask, config = probe
    label = _device_label(bench_device)
    sync = lambda: torch.cuda.synchronize(bench_device)

    cached_forward = MultiQueryCrossLambda.forward
    nocache_forward = _make_nocache_forward(cached_forward)

    def set_nocache(enabled: bool) -> None:
        MultiQueryCrossLambda.forward = nocache_forward if enabled else cached_forward

    # --- 优化后（当前实现）---
    set_nocache(False)
    def run_optimized() -> None:
        moebius(image, mask, config)

    torch.cuda.reset_peak_memory_stats(bench_device)
    opt = measure(
        "moebius.forward", run_optimized,
        warmup=WARMUP, rounds=RUNS, unit="s", sync=sync, extra={"gpu": label},
    )
    add_extra(
        "moebius.forward",
        peak_alloc_mb=round(torch.cuda.max_memory_allocated(bench_device) / 2**20),
        peak_reserved_mb=round(torch.cuda.max_memory_reserved(bench_device) / 2**20),
    )

    # --- 优化前（每步重做 gather）---
    set_nocache(True)
    try:
        base = measure(
            "moebius.forward.nocache", run_optimized,
            warmup=WARMUP, rounds=RUNS, unit="s", sync=sync, extra={"gpu": label},
        )
        out_nocache = moebius(image, mask, config)
    finally:
        set_nocache(False)

    record(
        "moebius.speedup", base.median / opt.median, "x",
        direction="higher", extra={"gpu": label},
    )

    # 位精确守卫：同 seed 下两条路径的最终 uint8 必须逐像素一致
    out_opt = moebius(image, mask, config)
    delta = np.abs(out_opt.astype(np.int16) - out_nocache.astype(np.int16))
    record("moebius.exactness.max_diff", int(delta.max()), "px")
    record("moebius.exactness.ndiff", int((delta > 0).sum()), "px")
    assert np.array_equal(out_opt, out_nocache), "rel_pos cache changed the output"
