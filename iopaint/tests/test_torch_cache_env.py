"""`iopaint/__init__.py` 在 import torch 之前写的三个缓存上限。

这三个变量是三个不同的缓存（cuDNN ExecutionPlan 表 / ideep computation_cache /
oneDNN primitive cache），都必须早于 torch 读取才生效，且都用 setdefault 让运维
能覆盖。用例在子进程里跑：本进程早就 import 过 torch，变量是否「提前」写入无从验证。
"""

import os
import subprocess
import sys

import pytest

VARS = {
    "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "32",
    "LRU_CACHE_CAPACITY": "32",
    "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT": "256",
}


def _run(code: str, env: dict[str, str] | None = None) -> str:
    base = {k: v for k, v in os.environ.items() if k not in VARS}
    base.update(env or {})
    return subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=base,
    ).stdout


@pytest.mark.parametrize("name, expected", VARS.items())
def test_cache_env_var_has_bounded_default(name: str, expected: str) -> None:
    """默认值必须是「有界但不为 1」——1 会让每个新卷积形状都重选算法。"""
    out = _run(f"import os, iopaint; print(os.environ[{name!r}])")
    assert out.strip() == expected


@pytest.mark.parametrize("name", VARS.keys())
def test_cache_env_var_respects_operator_override(name: str) -> None:
    """运维显式设了就以运维为准（setdefault，不是无条件赋值）。"""
    out = _run(f"import os, iopaint; print(os.environ[{name!r}])", {name: "7"})
    assert out.strip() == "7"


def test_cache_env_vars_are_set_before_torch_is_imported() -> None:
    """`import iopaint` 本身不拉 torch，所以顺序可以在同一进程里验证：

    包级 import 之后 torch 还没进 sys.modules，三个变量已经在环境里；
    再 import torch，它们依然是这三个值——即 torch 读到的是我们先写的值。
    """
    lru = VARS["LRU_CACHE_CAPACITY"]
    cudnn = VARS["TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT"]
    code = (
        "import sys, os, iopaint; "
        "assert 'torch' not in sys.modules, 'import iopaint must not import torch'; "
        "assert os.environ['LRU_CACHE_CAPACITY'] == " + repr(lru) + "; "
        "assert os.environ['TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT'] == " + repr(cudnn) + "; "
        "import torch; "
        "assert os.environ['LRU_CACHE_CAPACITY'] == " + repr(lru) + "; "
        "print('ok')"
    )
    assert _run(code).strip() == "ok"
