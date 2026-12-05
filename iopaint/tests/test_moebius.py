"""Moebius：λ 自注意力要求正方形输入，forward 自己缩放补边；cuDNN 只在循环内关闭。

权重 900MB + VAE 167MB：推理用例打成 slow，cuDNN 开关那两条不碰权重不打包。
"""
from typing import Iterator

import numpy as np
import pytest
import torch

from iopaint.model.moebius import Moebius
from iopaint.model.moebius.moebius_model import (
    _cudnn_disabled,
    _ddim_scheduler,
    _denoise_timesteps,
)
from iopaint.model_manager import ModelManager
from iopaint.schema import HDStrategy, InpaintRequest
from iopaint.tests.utils import check_device, current_dir, get_config, get_data

model_name = "hustvl/Moebius"


@pytest.fixture(autouse=True)
def cached_weights_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """只读本地缓存：权重没下过就直接 skip，测试不去访问 HF。"""
    monkeypatch.setattr(
        "iopaint.model.moebius.moebius_model.is_local_files_only",
        lambda **kwargs: True,
    )


@pytest.fixture
def restore_cudnn() -> Iterator[None]:
    old = torch.backends.cudnn.enabled
    yield
    torch.backends.cudnn.enabled = old


def test_cudnn_context_restores_flag(restore_cudnn: None) -> None:
    torch.backends.cudnn.enabled = True

    with _cudnn_disabled():
        assert torch.backends.cudnn.enabled is False

    assert torch.backends.cudnn.enabled is True


def test_cudnn_context_restores_on_error(restore_cudnn: None) -> None:
    torch.backends.cudnn.enabled = True

    with pytest.raises(RuntimeError):
        with _cudnn_disabled():
            assert torch.backends.cudnn.enabled is False
            raise RuntimeError("boom")

    assert torch.backends.cudnn.enabled is True


@pytest.mark.parametrize(
    "steps, expected_timesteps",
    [(20, 19), (16, 15), (10, 9), (1, 0)],
)
def test_moebius_steps_schedule(steps: int, expected_timesteps: int) -> None:
    """默认 20 步 → 19 个 timestep（旧行为逐像素一致）；低步数档按 strength 0.99 缩减。

    只算 scheduler，不碰权重，fast suite 就能钉住步数语义。
    """
    assert InpaintRequest().moebius_steps == 20
    scheduler = _ddim_scheduler()
    scheduler.set_timesteps(num_inference_steps=steps)
    assert len(_denoise_timesteps(scheduler, steps)) == expected_timesteps


def assert_inpaint(device: str, fx: float = 1, fy: float = 1) -> None:
    if not Moebius.is_downloaded():
        pytest.skip(f"{model_name} weights are not downloaded")

    check_device(device)
    model = ModelManager(name=model_name, device=torch.device(device), disable_nsfw=True)
    config = get_config(strategy=HDStrategy.ORIGINAL)
    img, mask = get_data(
        fx=fx,
        fy=fy,
        img_p=current_dir / "overture-creations-5sI6fQgYIuo.png",
        mask_p=current_dir / "overture-creations-5sI6fQgYIuo_mask.png",
    )

    res = model(img, mask, config)

    assert res.shape == img.shape
    changed = np.abs(res.astype(np.int16) - img[:, :, ::-1].astype(np.int16))
    selected = mask > 127
    # 掩膜内被重绘，掩膜外按 sd_keep_unmasked_area 保持原图
    assert changed[selected].mean() > 10
    assert changed[~selected].mean() < 1


# 权重 900MB + VAE 167MB：推理用例打成 slow，cuDNN 开关那两条不碰权重不打包。
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_moebius_inpaint(device: str) -> None:
    assert_inpaint(device)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cuda"])
def test_moebius_non_square(device: str) -> None:
    """640×480 不是正方形，λ 自注意力按 token 数开方解 h/w，必须由 forward 补成正方形。"""
    assert_inpaint(device, fx=1.25, fy=0.9375)
