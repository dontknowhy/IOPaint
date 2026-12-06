from importlib import import_module
from typing import Any, Dict, Tuple

from loguru import logger

from ..schema import InteractiveSegModel, Device, RealESRGANModel

# 插件类名在本模块里保持可访问（`from iopaint.plugins import RemoveBG` 照旧可用），
# 但模块导入本身不再 import 它们：六个插件各自拖着 timm / rembg / realesrgan，
# `iopaint start --model lama|cv2` 一个都用不上，以前光是这行 import 就要 ~2s。
# 改用 PEP 562 的模块级 __getattr__：名字第一次被取时才 import 子模块，结果写回
# globals()，所以 test_plugins_build 的 monkeypatch（setattr 到本模块）仍然生效。
_PLUGIN_ATTRS: Dict[str, Tuple[str, str]] = {
    "AnimeSeg": ("anime_seg", "AnimeSeg"),
    "GFPGANPlugin": ("gfpgan_plugin", "GFPGANPlugin"),
    "InteractiveSeg": ("interactive_seg", "InteractiveSeg"),
    "RealESRGANUpscaler": ("realesrgan", "RealESRGANUpscaler"),
    "RemoveBG": ("remove_bg", "RemoveBG"),
    "RestoreFormerPlugin": ("restoreformer", "RestoreFormerPlugin"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _PLUGIN_ATTRS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    value = getattr(import_module(f"{__name__}.{module_name}"), attr)
    globals()[name] = value
    return value


def _plugin_class(name: str) -> Any:
    """取插件类：先看模块命名空间（monkeypatch 会塞到这里），再走 __getattr__。"""
    value = globals().get(name)
    return value if value is not None else __getattr__(name)


def build_plugins(
    enable_interactive_seg: bool,
    interactive_seg_model: InteractiveSegModel,
    interactive_seg_device: Device,
    enable_remove_bg: bool,
    remove_bg_device: Device,
    remove_bg_model: str,
    enable_anime_seg: bool,
    enable_realesrgan: bool,
    realesrgan_device: Device,
    realesrgan_model: RealESRGANModel,
    enable_gfpgan: bool,
    gfpgan_device: Device,
    enable_restoreformer: bool,
    restoreformer_device: Device,
    no_half: bool,
) -> Dict:
    plugins = {}
    realesrgan_plugin = None
    if enable_interactive_seg:
        InteractiveSeg = _plugin_class("InteractiveSeg")
        logger.info(f"Initialize {InteractiveSeg.name} plugin")
        plugins[InteractiveSeg.name] = InteractiveSeg(
            interactive_seg_model, interactive_seg_device
        )

    if enable_remove_bg:
        RemoveBG = _plugin_class("RemoveBG")
        logger.info(f"Initialize {RemoveBG.name} plugin")
        plugins[RemoveBG.name] = RemoveBG(remove_bg_model, remove_bg_device)

    if enable_anime_seg:
        AnimeSeg = _plugin_class("AnimeSeg")
        logger.info(f"Initialize {AnimeSeg.name} plugin")
        plugins[AnimeSeg.name] = AnimeSeg()

    if enable_realesrgan:
        RealESRGANUpscaler = _plugin_class("RealESRGANUpscaler")
        logger.info(
            f"Initialize {RealESRGANUpscaler.name} plugin: {realesrgan_model}, {realesrgan_device}"
        )
        realesrgan_plugin = RealESRGANUpscaler(
            realesrgan_model,
            realesrgan_device,
            no_half=no_half,
        )
        plugins[RealESRGANUpscaler.name] = realesrgan_plugin

    if enable_gfpgan:
        GFPGANPlugin = _plugin_class("GFPGANPlugin")
        logger.info(f"Initialize {GFPGANPlugin.name} plugin")
        if enable_realesrgan:
            logger.info("Use realesrgan as GFPGAN background upscaler")
        else:
            logger.info(
                "GFPGAN no background upscaler, use --enable-realesrgan to enable it"
            )
        plugins[GFPGANPlugin.name] = GFPGANPlugin(
            gfpgan_device,
            upscaler=realesrgan_plugin,
        )

    if enable_restoreformer:
        RestoreFormerPlugin = _plugin_class("RestoreFormerPlugin")
        logger.info(f"Initialize {RestoreFormerPlugin.name} plugin")
        plugins[RestoreFormerPlugin.name] = RestoreFormerPlugin(
            restoreformer_device,
            upscaler=realesrgan_plugin,
        )
    return plugins
