"""`iopaint.model` 的惰性注册表。

启动期最贵的一段是 `import diffusers`（还要连上 timm/transformers），而
`iopaint start` 只为「扫磁盘看哪些 erase 权重在」就需要模型注册表。所以
`iopaint/model/__init__.py` 只保留表（名字 → 子模块/类），取值时才 import。
这几个用例守住三件事：包 import 不碰 diffusers、表与类属性不漂、取不到的
名字要报错而不是静默 None。
"""
import subprocess
import sys

import pytest

from iopaint.model import models


def test_import_model_package_does_not_import_diffusers() -> None:
    """启动提速的关键断言：光 import 包不该把 diffusers 拉进来。"""
    code = (
        "import sys; import iopaint.model; "
        "assert 'diffusers' not in sys.modules, sorted(m for m in sys.modules if 'diffusers' in m)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_scheduler_module_does_not_import_diffusers() -> None:
    """`iopaint.model.utils` 是每个 erase 模型的间接依赖（base.py），同样不能拖 diffusers。"""
    code = (
        "import sys; import iopaint.model.utils as u; "
        "assert callable(u.get_scheduler); "
        "assert 'diffusers' not in sys.modules, sorted(m for m in sys.modules if 'diffusers' in m)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("name", models.keys())
def test_registry_name_matches_class_name(name: str) -> None:
    """表里的键必须等于类自己的 `name`，否则 model_manager 按名字分派会错位。"""
    assert models[name].name == name


@pytest.mark.parametrize("name", models.keys())
def test_registry_erase_flag_matches_class(name: str) -> None:
    """表里第三列是 is_erase_model 的副本（扫描用），必须和类属性一致。"""
    from iopaint.model import _MODEL_MODULES

    assert models[name].is_erase_model is _MODEL_MODULES[name][2]


def test_unknown_name_raises_key_error() -> None:
    with pytest.raises(KeyError):
        models["not-a-model"]


def test_get_and_contains() -> None:
    assert models.get("not-a-model") is None
    assert "not-a-model" not in models
    assert "cv2" in models
