import os
import importlib.util
import shutil
import ctypes
import logging

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
# 下面三处是三个不同的缓存，默认上限对长跑服务来说太大，这里钉成有界值。
# 之所以被当成「CPU 内存泄漏」，是因为缓存的键包含卷积的每种 shape，而 base.py 的
# _pad_forward 用 pad_img_to_modulo 把每张图补到它自己的尺寸——真实流量下几乎每个
# 请求都是一个新键，于是只填不命中，RSS 单调爬到填满为止（不是真的泄漏）。
#   TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT: cuDNN v8 的 ExecutionPlan 表，默认 10000 条
#     ≈2GiB，且是 static thread_local，每线程一份。实测 ~0.17MB/条，256 条≈44MB，
#     耗时与默认值无差别。钉成 1 的代价是每个 conv 都重选算法：Moebius 的 19 步
#     循环从 6.8s 涨到 56s（该模型因此把循环包在 _cudnn_disabled 里）；而上限 ≥64
#     时循环开着 cuDNN 是 6.79s，关着是 6.83s。
#   LRU_CACHE_CAPACITY: ideep 的 computation_cache，默认 1024/线程。CPU 侧真正
#     决定 RSS 单调上升的是它：200 个不同 shape 下默认 +87MB，32 只 +4.8MB 且
#     与默认耗时相当，1 在多变形状下慢约 9%。必须 > 0（ideep 的 IDEEP_ENFORCE
#     会抛），所以原值才取 1 而不能取 0。
#   ONEDNN_PRIMITIVE_CACHE_CAPACITY: oneDNN 全局 primitive cache，默认 1024。
#     设成 1 时 CPU RSS 反而涨得更多（+145MB）、还慢 3-6%；32 是实测折中点。
# 三者都是 torch/oneDNN 首次用到时才读一次，但那个「首次」可能早于任何可控时机，
# 所以在 import torch 之前写进环境最稳；setdefault 让运维仍可覆盖。
# 注意 LRU_CACHE_CAPACITY 覆盖成非正数会让 ideep 抛错。
# https://github.com/pytorch/pytorch/issues/27971#issuecomment-1768868068
# https://github.com/pytorch/pytorch/issues/98688#issuecomment-1869288431
# https://github.com/pytorch/pytorch/issues/108334#issuecomment-1752763633
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "32")
os.environ.setdefault("LRU_CACHE_CAPACITY", "32")
os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "256")

# 镜像源与证书必须在首次 import huggingface_hub 之前进环境：hub 在 import 时把
# HF_ENDPOINT 固化成 constants.ENDPOINT，/requests 的 CA 也只认当时的
# REQUESTS_CA_BUNDLE。放在包初始化最前面，任何子模块 import 之前都跑到。
from iopaint.downloader import setup_download_env

setup_download_env()

import warnings

from PIL import Image

warnings.simplefilter("ignore", UserWarning)

# 防解压炸弹：Pillow 的 Image.MAX_IMAGE_PIXELS 是进程级全局，无法按请求来源
# 区分内网/外网，而解码又并发跑在线程池里，逐请求改写全局会互相踩。因此这里
# 关掉 Pillow 的内置检查，改由 helper.check_image_pixels 按来源显式执行：
# 外网沿用 1 亿像素上限（EXTERNAL_MAX_IMAGE_PIXELS，>上限告警、>2×上限抛错，
# 与 Pillow 原生语义一致），内网来源（回环/私有网段）不限制（max_pixels=None）。
Image.MAX_IMAGE_PIXELS = None


def fix_window_pytorch():
    # copy from: https://github.com/comfyanonymous/ComfyUI/blob/5cbaa9e07c97296b536f240688f5a19300ecf30d/fix_torch.py#L4
    import platform

    try:
        if platform.system() != "Windows":
            return
        torch_spec = importlib.util.find_spec("torch")
        for folder in torch_spec.submodule_search_locations:
            lib_folder = os.path.join(folder, "lib")
            test_file = os.path.join(lib_folder, "fbgemm.dll")
            dest = os.path.join(lib_folder, "libomp140.x86_64.dll")
            if os.path.exists(dest):
                break

            with open(test_file, "rb") as f:
                contents = f.read()
                if b"libomp140.x86_64.dll" not in contents:
                    break
            try:
                ctypes.cdll.LoadLibrary(test_file)
            except FileNotFoundError:
                logging.warning("Detected pytorch version with libomp issue, patching.")
                shutil.copyfile(os.path.join(lib_folder, "libiomp5md.dll"), dest)
    except Exception:
        pass


def entry_point():
    # To make os.environ["XDG_CACHE_HOME"] = args.model_cache_dir works for diffusers
    # https://github.com/huggingface/diffusers/blob/be99201a567c1ccd841dc16fb24e88f7f239c187/src/diffusers/utils/constants.py#L18
    from iopaint.cli import typer_app

    fix_window_pytorch()

    typer_app()
