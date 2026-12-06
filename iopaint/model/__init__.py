"""模型注册表。

`models` 是「按名字延迟 import」的：`iopaint start --model lama` 启动时只需扫一遍
磁盘看哪些权重在，用不着把 20 个模型模块（controlnet/anytext 会把 diffusers、timm、
transformers 一起拖进来）全 import 一遍 —— 那一轮以前要 ~4s。表里第三列是各类的
`is_erase_model`，扫描可用模型时只看这一列，diffusion 模型模块就完全不必 import。
"""
from importlib import import_module
from typing import Any, Dict, Iterator, List, Tuple

# name -> (子模块, 类名, is_erase_model)：名称/标志取自各类自己的类属性，别在这里改。
_MODEL_MODULES: Dict[str, Tuple[str, str, bool]] = {
    "lama": ("lama", "LaMa", True),
    "anime-lama": ("lama", "AnimeLaMa", True),
    "ldm": ("ldm", "LDM", True),
    "zits": ("zits", "ZITS", True),
    "mat": ("mat", "MAT", True),
    "fcf": ("fcf", "FcF", True),
    "cv2": ("opencv2", "OpenCV2", True),
    "manga": ("manga", "Manga", True),
    "migan": ("mi_gan", "MIGAN", True),
    "hustvl/Moebius": ("moebius", "Moebius", True),
    "runwayml/stable-diffusion-inpainting": ("sd", "SD15", False),
    "Sanster/anything-4.0-inpainting": ("sd", "Anything4", False),
    "Sanster/Realistic_Vision_V1.4-inpainting": ("sd", "RealisticVision14", False),
    "stabilityai/stable-diffusion-2-inpainting": ("sd", "SD2", False),
    "Fantasy-Studio/Paint-by-Example": ("paint_by_example", "PaintByExample", False),
    "timbrooks/instruct-pix2pix": ("instruct_pix2pix", "InstructPix2Pix", False),
    "kandinsky-community/kandinsky-2-2-decoder-inpaint": ("kandinsky", "Kandinsky22", False),
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1": ("sdxl", "SDXL", False),
    "Sanster/PowerPaint-V1-stable-diffusion-inpainting": ("power_paint.power_paint", "PowerPaint", False),
    "Sanster/AnyText": ("anytext.anytext_model", "AnyText", False),
}

# 不在注册表里、但历史上从本包 import 的构造器（model_manager 按类型分派时才需要）。
_EXTRA_CLASSES: Dict[str, Tuple[str, str]] = {
    "ControlNet": ("controlnet", "ControlNet"),
    "SD": ("sd", "SD"),
    "SDXL": ("sdxl", "SDXL"),
    "BrushNetWrapper": ("brushnet.brushnet_wrapper", "BrushNetWrapper"),
    "BrushNetXLWrapper": ("brushnet.brushnet_xl_wrapper", "BrushNetXLWrapper"),
    "PowerPaintV2": ("power_paint.power_paint_v2", "PowerPaintV2"),
}


def _load(module_name: str, attr: str) -> Any:
    return getattr(import_module(f"{__name__}.{module_name}"), attr)


class _ModelRegistry(dict):
    """name -> 模型类，取值时才 import 并缓存。字典接口保持可用（遍历只在测试里有）。"""

    def __getitem__(self, name: str) -> Any:
        try:
            return dict.__getitem__(self, name)
        except KeyError:
            module_name, attr, _ = _MODEL_MODULES[name]
            value = _load(module_name, attr)
            dict.__setitem__(self, name, value)
            return value

    def get(self, name: str, default: Any = None) -> Any:
        try:
            return self[name]
        except KeyError:
            return default

    def __contains__(self, name: object) -> bool:
        return name in _MODEL_MODULES or dict.__contains__(self, name)

    def __iter__(self) -> Iterator[str]:
        return iter(_MODEL_MODULES)

    def __len__(self) -> int:
        return len(_MODEL_MODULES)

    def keys(self) -> Any:
        return list(_MODEL_MODULES)

    def values(self) -> Any:
        return [self[name] for name in _MODEL_MODULES]

    def items(self) -> Any:
        return [(name, self[name]) for name in _MODEL_MODULES]


models = _ModelRegistry()


def erase_model_names() -> List[str]:
    """可用模型扫描用：只列 is_erase_model 的名字，避免 import diffusion 模型模块。"""
    return [name for name, (_, _, is_erase) in _MODEL_MODULES.items() if is_erase]


def resolve(name: str) -> Any:
    """按属性名取构造器（ControlNet/SD/SDXL/BrushNet*/PowerPaintV2）。"""
    module_name, attr = _EXTRA_CLASSES[name]
    value = _load(module_name, attr)
    globals()[name] = value
    return value


def __getattr__(name: str) -> Any:
    if name not in _EXTRA_CLASSES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return resolve(name)
