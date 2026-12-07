import os
from contextlib import contextmanager
from typing import Any, Iterator

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from iopaint.const import MOEBIUS_NAME
from iopaint.model.utils import is_local_files_only, set_seed
from iopaint.schema import InpaintRequest

from ..base import InpaintModel
from .removal_model import RemovalModel

MOEBIUS_VAE_NAME = "hustvl/PixelHacker"
MOEBIUS_WEIGHT_FILE = "pretrained/diffusion_pytorch_model.bin"
MOEBIUS_VAE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.bin")

# Moebius 的学生 UNet 配置，照搬上游 config/model_cfg/moebius.yaml 的 `model:` 段，
# 另外补上 build_removal_model 算出来的 sample_size(=512/8) 与 num_embeddings。
# 直接写成常量而不是随包发 yaml：这份配置是权重的一部分（键名/形状必须匹配），
# 不需要用户改，也免掉 setup.py 的 package_data 例外。
MODEL_CONFIG: dict[str, Any] = dict(
    sample_size=64,
    in_channels=9,
    out_channels=4,
    attention_head_dim=8,
    conv_in_kernel=3,
    conv_out_kernel=3,
    cross_attention_dim=768,
    encoder_hid_dim=3072,
    encoder_hid_dim_type="text_proj",
    projection_class_embeddings_input_dim=2560,
    use_lambda_cross_attn=True,
    use_local_self_attn=True,
    down_block_types=("DWMixTFDownBlock2D",) * 3,
    mid_block_type=None,
    up_block_types=("DWMixTFUpBlock2D",) * 3,
    block_out_channels=[320, 640, 1280],
    mix_mlp_ratio=2.5,
    num_embeddings=20,
)
NUM_EMBEDDINGS: int = MODEL_CONFIG["num_embeddings"]
EMBEDDING_DIM: int = MODEL_CONFIG["encoder_hid_dim"]

# 推理超参固定为上游 infer/utils.py 的默认值（不是 InpaintRequest 的 50 步/7.5 CFG）：
# 这个模型按 512²、20 步训练，步数翻倍既慢又不会更好。
IMAGE_SIZE = 512
NUM_STEPS = 20
GUIDANCE_SCALE = 2.5
STRENGTH = 0.99
NOISE_OFFSET = 0.0357


@contextmanager
def _cudnn_disabled() -> Iterator[None]:
    """去噪循环里临时关掉 cuDNN。

    这是对 `TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT` 的保险，不是必需：`iopaint/__init__.py`
    默认钉 256，这个 UNet 在 64² latent 下的卷积配置数装得下，循环开着 cuDNN 实测
    6.79s、关着 6.83s，差别在噪声里。但如果运维把它覆盖回很小的值（早期版本是 1），
    每步几十个卷积配置全部 miss 就要重选算法：实测上限=1 时单步从 0.33s 涨到 3.1s，
    20 步约 60s；上限 8/16 仍有 21/20s。所以这里按需关掉——这个 UNet 在 64² 上本来
    也从 cuDNN 拿不到加速，关掉不亏。循环外恢复原值，VAE 的编解码仍用 cuDNN。
    """
    previous = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False
    try:
        yield
    finally:
        torch.backends.cudnn.enabled = previous


def _ddim_scheduler() -> Any:
    from diffusers import DDIMScheduler

    return DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        clip_sample=False,
    )


def _denoise_timesteps(scheduler: Any, steps: int) -> Any:
    """strength=0.99 → 丢掉第一个 timestep，返回真正要跑的 DDIM 步。"""
    init_timestep = min(int(steps * STRENGTH), steps)
    t_start = max(steps - init_timestep, 0)
    return scheduler.timesteps[t_start * scheduler.order :]


class Moebius(InpaintModel):
    name = MOEBIUS_NAME
    is_erase_model = True

    @staticmethod
    def download(local_files_only: bool = False) -> tuple[str, str]:
        weight_path = hf_hub_download(
            repo_id=MOEBIUS_NAME,
            filename=MOEBIUS_WEIGHT_FILE,
            local_files_only=local_files_only,
        )
        vae_files = [
            hf_hub_download(
                repo_id=MOEBIUS_VAE_NAME,
                filename=filename,
                local_files_only=local_files_only,
            )
            for filename in MOEBIUS_VAE_FILES
        ]
        return weight_path, os.path.dirname(vae_files[0])

    @staticmethod
    def is_downloaded() -> bool:
        try:
            Moebius.download(local_files_only=True)
            return True
        except Exception:
            return False

    def init_model(self, device: torch.device, **kwargs: Any) -> None:
        from diffusers.models import AutoencoderKL
        # UNet 那份实现 import 了 diffusers 一大片；只有真跑 Moebius 才需要，
        # 放在这里就不会拖慢 `iopaint start --model lama` 的启动扫描。
        from .unet_lambda_prune_lite import (
            UNet2DLambdaDWConvMixFFNConditionModel_prune_down_mid_up_block_8x8,
        )

        weight_path, vae_dir = self.download(is_local_files_only(**kwargs))

        diff_model = UNet2DLambdaDWConvMixFFNConditionModel_prune_down_mid_up_block_8x8(
            **MODEL_CONFIG
        )
        # 上游 pipeline 用 dtype=torch.float 跑（infer/utils.py:build_pipeline），
        # 512² 下实测峰值约 2GB，不需要 fp16，也不引入半精度的数值风险。
        self.model = RemovalModel(diff_model, NUM_EMBEDDINGS, EMBEDDING_DIM)
        state_dict = torch.load(weight_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.to(device=device, dtype=torch.float32).eval()

        self.vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=torch.float32)
        self.vae.to(device=device).eval()
        self.device = device

        self.scheduler = _ddim_scheduler()
        half = NUM_EMBEDDINGS // 2
        cond = torch.arange(half, dtype=torch.int64, device=device).unsqueeze(0)
        uncond = torch.arange(half, NUM_EMBEDDINGS, dtype=torch.int64, device=device).unsqueeze(0)
        # CFG 的两条分支拼在一起，配合 predict_noise 里把输入翻倍
        self.input_ids = torch.cat([uncond, cond])

    def forward_post_process(
        self,
        result: np.ndarray,
        image: np.ndarray,
        mask: np.ndarray,
        config: InpaintRequest,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """掩膜边缘做高斯羽化。

        上游 paste 分支用 `GaussianBlur(radius=3)` 的 mask 与原图混合
        （pipeline.py:_post_process），等价于这里把 mask 先模糊再交给基类的
        alpha 合成，避免接缝处出现一条硬边。
        """
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return result, image, cv2.GaussianBlur(mask, (7, 7), 0)

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(image).latent_dist.sample() * self.vae.config.scaling_factor

    def _predict_noise(
        self,
        noisy_latents: torch.Tensor,
        mask_latents: torch.Tensor,
        masked_latents: torch.Tensor,
        timestep: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        # 9 通道：noisy latent + mask + 被挖掉待修区域的图像 latent
        latent_model_input = torch.cat(
            [
                torch.cat([noisy_latents] * 2),
                torch.cat([mask_latents] * 2),
                torch.cat([masked_latents] * 2),
            ],
            dim=1,
        )
        noise_pred = self.model(latent_model_input, timesteps=timestep, input_ids=input_ids).sample
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
        return noise_pred_uncond + GUIDANCE_SCALE * (noise_pred_cond - noise_pred_uncond)

    @torch.no_grad()
    def forward(
        self, image: np.ndarray, mask: np.ndarray, config: InpaintRequest
    ) -> np.ndarray:
        """Input image and output image have same size
        image: [H, W, C] RGB
        mask: [H, W, C] 255 means area to repaint
        return: BGR IMAGE
        """
        mask = mask[:, :, 0]
        height, width = image.shape[:2]

        # λ 自注意力把 token 数当完全平方数解回 h/w（vanilla_lambda.py 的
        # `h = w = int(x.shape[1] ** 0.5)`），非正方形输入直接报 EinopsError。
        # 所以先把长边缩到 IMAGE_SIZE，再把短边用边缘复制补成正方形——等比缩放
        # 而不是直接拉成 512²，避免 16:9 这类图被压掉一半细节。
        scale = IMAGE_SIZE / max(height, width)
        fit_h = max(1, min(IMAGE_SIZE, round(height * scale)))
        fit_w = max(1, min(IMAGE_SIZE, round(width * scale)))
        if (fit_h, fit_w) != (height, width):
            image = cv2.resize(image, (fit_w, fit_h), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (fit_w, fit_h), interpolation=cv2.INTER_NEAREST)
        pad_top = (IMAGE_SIZE - fit_h) // 2
        pad_left = (IMAGE_SIZE - fit_w) // 2
        if (fit_h, fit_w) != (IMAGE_SIZE, IMAGE_SIZE):
            image = cv2.copyMakeBorder(
                image, pad_top, IMAGE_SIZE - fit_h - pad_top,
                pad_left, IMAGE_SIZE - fit_w - pad_left,
                cv2.BORDER_REPLICATE,
            )
            mask = cv2.copyMakeBorder(
                mask, pad_top, IMAGE_SIZE - fit_h - pad_top,
                pad_left, IMAGE_SIZE - fit_w - pad_left,
                cv2.BORDER_CONSTANT, value=0,
            )

        set_seed(config.sd_seed)
        device, dtype = self.device, torch.float32

        image_t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        image_t = (image_t.to(device=device, dtype=dtype) / 255.0) * 2 - 1
        mask_t = torch.from_numpy(
            (mask.astype(np.float32) / 255.0 >= 0.5).astype(np.float32)
        ).to(device=device, dtype=dtype)
        masked_image = image_t * (1 - mask_t).unsqueeze(0)

        latents = self._encode(image_t)
        masked_latents = self._encode(masked_image)
        latent_h, latent_w = latents.shape[-2:]
        mask_latents = F.interpolate(mask_t.unsqueeze(0).unsqueeze(0), size=(latent_h, latent_w))

        # 默认 NUM_STEPS（20）与旧行为逐像素一致；低步数档经 --moebius-steps /
        # config.json 显式开启，是有损加速（步数越少越快，掩膜内细节越糊）。
        steps = getattr(config, "moebius_steps", NUM_STEPS)
        self.scheduler.set_timesteps(num_inference_steps=steps, device=device)
        timesteps = _denoise_timesteps(self.scheduler, steps)

        noise = torch.randn_like(latents)
        noise = noise + NOISE_OFFSET * torch.randn(
            (1, latents.shape[1], 1, 1), device=device, dtype=dtype
        )
        noisy_latents = self.scheduler.add_noise(latents, noise, timesteps[:1])

        with _cudnn_disabled():
            for t in timesteps:
                t = t.unsqueeze(0)
                noise_pred = self._predict_noise(
                    noisy_latents, mask_latents, masked_latents, t, self.input_ids
                )
                noisy_latents = self.scheduler.step(noise_pred, t, noisy_latents).prev_sample

        decoded = self.vae.decode(noisy_latents / self.vae.config.scaling_factor).sample
        decoded = ((decoded + 1) / 2).clamp(0, 1)[0, :, pad_top : pad_top + fit_h, pad_left : pad_left + fit_w]
        output = (decoded.permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
        if output.shape[:2] != (height, width):
            output = cv2.resize(output, (width, height), interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
