"""Python 侧的 i18n 基建：可扩展的语言包加载 + CLI 文案 + `gr.I18n` 组装。

翻译文件放在 `iopaint/locales/<locale>.json`（BCP 47，例如 `zh-CN.json`）：放进一个
文件即自动注册成一门语言。目录里有两个命名空间：

- `web_config.*`：Gradio 配置页，`build_i18n()` 交给 Gradio 前端按浏览器语言选择；
- `cli.*`：命令行帮助与报错，`cli_text()` 按 `IOPAINT_LOCALE` / `LC_ALL` /
  `LC_MESSAGES` / `LANG` 选择（见 `resolve_cli_locale()`）。

英文目录由 `const.py` 的 `*_HELP` 常量 + web_config / CLI 自有文案在 `build_en_catalog()`
/ `build_en_cli_catalog()` 里组装：`web_config` 复用常量里的长解释，CLI 用自己的一行文案；
`iopaint/locales/en.json` 若存在会覆盖它。

本模块不导入 gradio（`build_i18n()` 里懒导入），所以校验脚本 / 单测可以在任意环境
里导入它，`const.py` 也同样不依赖 gradio。
"""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from loguru import logger

if TYPE_CHECKING:
    import gradio as gr

from iopaint.const import (
    ANIMESEG_HELP,
    CPU_OFFLOAD_HELP,
    CPU_TEXTENCODER_HELP,
    DISABLE_NSFW_HELP,
    EXPORT_FORCE_HELP,
    EXPORT_FORMAT_HELP,
    EXPORT_MODE_HELP,
    EXPORT_PNG_COMPRESS_LEVEL_HELP,
    EXPORT_QUALITY_HELP,
    EXPORT_SUBSAMPLING_HELP,
    EXPORT_WEBP_LOSSLESS_HELP,
    FORCE_FP16_HELP,
    GFPGAN_HELP,
    GPU_ID_HELP,
    INBROWSER_HELP,
    INPUT_HELP,
    INTERACTIVE_SEG_HELP,
    INTERACTIVE_SEG_MODEL_HELP,
    LOCAL_FILES_ONLY_HELP,
    LOW_MEM_HELP,
    TORCH_COMPILE_HELP,
    MASK_DIR_HELP,
    MODEL_DIR_HELP,
    NO_HALF_HELP,
    OUTPUT_DIR_HELP,
    QUALITY_HELP,
    REALESRGAN_HELP,
    REMOVE_BG_DEVICE_HELP,
    REMOVE_BG_HELP,
    RESTOREFORMER_HELP,
)

DEFAULT_LOCALE = "en"
LOCALES_DIR = Path(__file__).parent / "locales"


def build_en_catalog() -> Dict[str, Any]:
    """英文目录 = 规范源。key 用 Gradio/svelte-i18n 的点分命名空间（会嵌套查找）。"""
    return {
        "web_config": {
            "config_file": "Config file",
            "save": "Save configurations",
            "tab_common": "Common",
            "tab_plugins": "Plugins",
            "host": "Host",
            "port": "Port",
            "inbrowser": INBROWSER_HELP,
            "recommend_models": "Recommended Models",
            "downloaded_models": "Downloaded Models",
            "model": (
                "Current Model. Model will be automatically downloaded. "
                "You can select a model in Recommended Models or Downloaded Models "
                "or manually enter the SD/SDXL model ID from HuggingFace, for "
                "example, runwayml/stable-diffusion-inpainting."
            ),
            "device": "Device",
            "gpu_id": f"GPU index {GPU_ID_HELP}",
            "quality": f"Image Quality ({QUALITY_HELP})",
            "revision_cache_mb": (
                "In-process canonical revision cache budget in MB. "
                "0 disables the lossless revision path; the single-entry cap is "
                "half of this value."
            ),
            "delta_compress": (
                "Compress undo patches with zstd. Requires the optional zstandard "
                "dependency; falls back to raw patches when it is absent."
            ),
            "stateless_lossless": (
                "Stateless lossless: encode /inpaint responses as PNG so every "
                "round stays lossless without the revision cache "
                "(about 1.5s extra per round)."
            ),
            "wire_format": (
                "Wire format used when stateless lossless is enabled: "
                "png (faster) or webp (smaller, slower)."
            ),
            "export_force": EXPORT_FORCE_HELP,
            "export_format": EXPORT_FORMAT_HELP,
            "export_quality": EXPORT_QUALITY_HELP,
            "export_subsampling": EXPORT_SUBSAMPLING_HELP,
            "export_mode": EXPORT_MODE_HELP,
            "export_png_compress_level": EXPORT_PNG_COMPRESS_LEVEL_HELP,
            "export_webp_lossless": EXPORT_WEBP_LOSSLESS_HELP,
            "empty_cache_after_inpaint": (
                "Empty CUDA cache after each inpainting. "
                "Disabled by default for faster repeated inference."
            ),
            "hd_strategy_crop_margin": (
                "Crop margin (px) for hd_strategy=Crop. "
                "Applies to erase and diffusion models."
            ),
            "moebius_steps": (
                "Moebius denoising steps (1-20, default 20). "
                "20 is pixel-identical to the original; fewer steps are faster but "
                "change the output."
            ),
            "moebius_steps_quality_note": (
                "Guidance (512² image, seed 42, compared with 20 steps on P104-100): "
                "12 steps is the conservative limit, 10 is borderline, 8 is visibly blurred."
            ),
            "moebius_steps_quality_col_steps": "Steps",
            "moebius_steps_quality_col_speed": "Speed",
            "moebius_steps_quality_col_quality": "Quality vs 20 steps",
            "moebius_steps_quality_20": "Reference (pixel-identical)",
            "moebius_steps_quality_16": "Almost no visible difference",
            "moebius_steps_quality_14": "Barely visible difference",
            "moebius_steps_quality_12": "Conservative limit; slight softening when magnified",
            "moebius_steps_quality_10": "Borderline; lattice starts to blur",
            "moebius_steps_quality_8": "Visibly blurred; details washed out",
            "no_half": NO_HALF_HELP,
            "force_fp16": FORCE_FP16_HELP,
            "cpu_offload": CPU_OFFLOAD_HELP,
            "low_mem": LOW_MEM_HELP,
            "torch_compile": TORCH_COMPILE_HELP,
            "cpu_textencoder": CPU_TEXTENCODER_HELP,
            "disable_nsfw_checker": DISABLE_NSFW_HELP,
            "local_files_only": LOCAL_FILES_ONLY_HELP,
            "model_dir": MODEL_DIR_HELP,
            "input": f"Input file or directory. {INPUT_HELP}",
            "output_dir": f"Output directory. {OUTPUT_DIR_HELP}",
            "mask_dir": f"Mask directory. {MASK_DIR_HELP}",
            "enable_interactive_seg": INTERACTIVE_SEG_HELP,
            "interactive_seg_model": f"Segment Anything models. {INTERACTIVE_SEG_MODEL_HELP}",
            "interactive_seg_device": "Segment Anything Device",
            "enable_remove_bg": REMOVE_BG_HELP,
            "remove_bg_device": REMOVE_BG_DEVICE_HELP,
            "remove_bg_model": "Remove bg model",
            "enable_anime_seg": ANIMESEG_HELP,
            "enable_realesrgan": REALESRGAN_HELP,
            "realesrgan_device": "RealESRGAN Device",
            "realesrgan_model": "RealESRGAN model",
            "enable_gfpgan": GFPGAN_HELP,
            "gfpgan_device": "GFPGAN Device",
            "enable_restoreformer": RESTOREFORMER_HELP,
            "restoreformer_device": "RestoreFormer Device",
            # 后端 save_config 的动态消息：服务端按请求 locale 用 translate() 取用，
            # 英文串与迁移前的返回值逐字一致（老测试/老日志不受影响）。
            "msg_save_success": "[{time}] Successful save config to: {path}",
            "msg_input_missing": "[Error] Input file or directory does not exist",
            "msg_save_failed": "Save configure file failed: {error}",
        },
        **build_en_cli_catalog(),
    }


def build_en_cli_catalog() -> Dict[str, Any]:
    """CLI（typer）的英文目录 = 规范源。

    CLI 自己的文案不复用 `web_config` 的长解释：Gradio 表单能放下几行说明，命令行不行。
    每条 help 只写「这个开关做什么」、允许值（括号内）和会改变语义的约束，不写理由、
    性能数字或已被 typer 打印的默认值。其他语言在 `iopaint/locales/<locale>.json` 的
    `cli.*` 下补齐相同 key 即可。

    `{...}` 是 `translate()` 手工替换的占位符，调用方传同名参数。
    """
    return {
        "cli": {
            "command": {
                "install_plugins_packages": "Install plugin dependencies",
                "download": "Download a model from HuggingFace",
                "list": "List downloaded models",
                "run": "Batch process images",
                "start": "Start IOPaint server",
                "start_web_config": "Start IOPaint web config page",
            },
            "help": {
                # Typer 用 Rich 渲染 help，`[...]` 会被当成 markup 吞掉；转义开括号
                # 才能显示字面量方括号（同时转义闭括号会留下反斜杠）。
                "model": "Model name: an erase model or an SD/SDXL model id on "
                "HuggingFace (list below)",
                "run_model": "Model name, see `iopaint start --help` for the list",
                "download_model": (
                    "HuggingFace model id, e.g. runwayml/stable-diffusion-inpainting"
                ),
                "host": "Listen address",
                "port": "Listen port",
                "device": "Device: {values}",
                "device_values": "cpu | cuda | cuda:N | mps",
                "gpu_id": "GPU index when --device is cuda, same as --device cuda:N",
                "image": "Image directory or file",
                "mask": "Mask directory (files named like the images) or one mask file "
                "for all images",
                "output": "Output directory or file",
                "config": "Inpaint options as a JSON file",
                "start_config": "JSON file with these options",
                "concat": "Write original, mask and result into one image",
                "revision_cache_mb": "Revision cache size in MB, 0 disables it",
                "delta_compress": "Compress undo patches with zstd (requires zstandard)",
                "stateless_lossless": "Keep /inpaint rounds lossless without the "
                "revision cache",
                "wire_format": "Wire format for --stateless-lossless: png or webp",
                "empty_cache_after_inpaint": "Call torch.cuda.empty_cache() after each "
                "inpaint",
                "model_dir": "Model directory (sets XDG_CACHE_HOME)",
                "inbrowser": "Open the web UI in the default browser",
                "low_mem": "Enable attention slicing and VAE tiling",
                "no_half": "Load diffusion models in fp32 (use if results are black or "
                "green)",
                "force_fp16": "Load diffusion models in fp16 even where fp16 is slower, "
                "--no-half wins",
                "cpu_offload": "Offload diffusion model weights to CPU RAM",
                "torch_compile": "Compile the diffusion UNet with torch.compile (CUDA "
                "compute capability 7.0+, plain SD/SDXL only, ignored with --cpu-offload)",
                "disable_nsfw_checker": "Disable the diffusion model NSFW checker",
                "cpu_textencoder": "Run the diffusion text encoder on CPU",
                "local_files_only": "Use local model files only, never contact "
                "HuggingFace",
                "input": "Image file or directory to open in the web UI",
                "mask_dir": "Mask directory shown in the file manager",
                "output_dir": "Directory to save results in",
                "quality": "JPEG/WebP quality for /inpaint responses, 0-100",
                "export_quality": "JPEG/WebP export quality, 1-100",
                "export_subsampling": "JPEG export chroma subsampling: 444, 420 or keep "
                "(source)",
                "export_mode": "JPEG export mode: dct_patch (lossless outside the mask) "
                "or full",
                "export_force": "Ignore the request's export options, use the export_* "
                "settings",
                "export_format": "Export format: jpeg, png, webp, bmp or tiff (empty: "
                "keep source)",
                "export_png_compress_level": "PNG zlib compression level, 0-9",
                "export_webp_lossless": "Encode WebP exports losslessly",
                "export_webp_lossy": "Encode WebP exports lossy (uses "
                "--export-quality)",
                "hd_strategy_crop_margin": "Crop margin in pixels around the mask box "
                "when hd_strategy=Crop",
                "hd_strategy_crop_merge": "Merge overlapping crops into one pass "
                "(changes pixels inside the mask)",
                "hd_strategy_crop_merge_max_pixels": "Pixel area cap for a merged crop",
                "dynamic_context": "JSON file of DynamicContextConfig fields, used "
                "when hd_strategy=Dynamic",
                "moebius_steps": "Moebius denoising steps",
                "enable_interactive_seg": "Enable interactive segmentation (Segment "
                "Anything)",
                "interactive_seg_model": "Segment Anything model, larger is more "
                "accurate but slower",
                "interactive_seg_device": "Device for interactive segmentation",
                "enable_remove_bg": "Enable background removal",
                "remove_bg_device": "Device for background removal, cuda supports "
                "briaai models only",
                "remove_bg_model": "Background removal model",
                "enable_anime_seg": "Enable anime segmentation (CPU only)",
                "enable_realesrgan": "Enable Real-ESRGAN super resolution",
                "realesrgan_device": "Device for Real-ESRGAN",
                "realesrgan_model": "Real-ESRGAN model",
                "enable_gfpgan": "Enable GFPGAN face restoration",
                "gfpgan_device": "Device for GFPGAN",
                "enable_restoreformer": "Enable RestoreFormer face restoration",
                "restoreformer_device": "Device for RestoreFormer",
                "config_file": "Config file to edit",
            },
            # 帮助面板标题：`iopaint start --help` 按功能分组，避免一屏几十个选项连成一片。
            "panel": {
                "model": "Model",
                "diffusion": "Diffusion",
                "inpaint": "Inpaint",
                "export": "Export",
                "hd": "HD strategy",
                "plugins": "Plugins",
            },
            # `iopaint start --help` 末尾的模型清单：帮助表格的列宽放不下完整 model id
            # （会被截断成 `runwayml/stable…`），epilog 按整幅宽度排版。
            "epilog": {
                "start_models": "Erase models: \\[{erase_models}]\n\n"
                "Diffusion models: \\[{diffusion_models}]",
            },
            "error": {
                "export_format": "Invalid --export-format '{value}'. "
                "Choose one of: {choices}",
                "model_download": "Failed to download model {model}: {error}",
                "dynamic_context": "Invalid --dynamic-context '{path}': {error}",
                "input_missing": "invalid --input: {input} not exists",
                "mask_dir_missing": "invalid --mask-dir: {mask_dir} not exists",
                "output_dir_required": "invalid --output-dir: --output-dir must be set "
                "when --input is a directory",
                "start_failed": "Failed to start IOPaint: {error}",
                "device_index": "Invalid --device '{spec}': index must be a "
                "non-negative integer, e.g. cuda:1. Valid values: {values}",
                "device": "Invalid --device '{spec}'. Valid values: {values}",
                "device_conflict": "--device '{spec}' conflicts with --gpu-id {gpu_id}, "
                "keep only one",
                "gpu_needs_cuda": "GPU index is only valid with device=cuda, but current "
                "device is '{device}'",
                "gpu_env": "Environment variable {env} must be a non-negative integer, "
                "got '{value}'",
                "gpu_out_of_range": "GPU index {gpu_id} is out of range, only {count} "
                "CUDA device(s) are visible: {gpus}",
                "batch_output_not_dir": "invalid --output: when image is a directory, "
                "output should be a directory",
                "batch_empty_image": "invalid --image: empty image folder",
                "batch_empty_mask": "invalid --mask: empty mask folder",
                "inspect_failed": "Failed to inspect {path}: {error}",
                "model_file_load_failed": "Failed to load {path}: {error}",
                "md5_mismatch_deleted": "Model md5: {md5}, expected md5: {expected}, "
                "wrong model deleted. Please restart iopaint."
                "If you still have errors, please try download model manually first "
                "https://lama-cleaner-docs.vercel.app/install/download_model_manually.\n",
                "md5_mismatch_delete_hint": "Model md5: {md5}, expected md5: {expected}, "
                "please delete {path} and restart iopaint.",
                "md5_mismatch": "Model md5 mismatch for {path}, please delete it and "
                "restart iopaint.",
                "load_failed_issue": "Failed to load model {path},"
                "please submit an issue at https://github.com/Sanster/IOPaint/issues and "
                "include a screenshot of the error:\n{error}",
                "load_failed": "Failed to load model {path}: {error}",
                "hf_fetch": "Fetching model from HuggingFace failed. "
                "If this is your first time downloading the model, you may need to set up "
                "proxy in terminal."
                "If the model has already been downloaded, you can add --local-files-only "
                "when starting.",
                "realesrgan_model": "Unknown RealESRGAN model name: {name}",
                "remove_bg_upgrade": "To use birefnet models, please upgrade rembg to "
                ">= 2.0.59. pip install -U rembg",
            },
        }
    }


def load_catalogs() -> Dict[str, Dict[str, Any]]:
    """`{locale: 目录}`：内置 en + `iopaint/locales/*.json`（文件名即 locale 码）。"""
    catalogs: Dict[str, Dict[str, Any]] = {DEFAULT_LOCALE: build_en_catalog()}
    if not LOCALES_DIR.is_dir():
        return catalogs
    for path in sorted(LOCALES_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Skipping invalid locale file {path}: {e}")
            continue
        if not isinstance(data, dict):
            logger.warning(f"Skipping locale file {path}: top level must be an object")
            continue
        catalogs[path.stem] = data
    return catalogs


def _parse_accept_language(accept_language: str) -> List[Tuple[float, str]]:
    """把 `Accept-Language` 解析成 `(q, tag)` 列表，按 q 从大到小排序。"""
    parsed: List[Tuple[float, str]] = []
    for raw in accept_language.split(","):
        part = raw.strip()
        if not part:
            continue
        tag, _, params = part.partition(";")
        tag = tag.strip()
        if not tag or tag == "*":
            continue
        quality = 1.0
        for param in params.split(";"):
            param = param.strip()
            if param.startswith("q="):
                try:
                    quality = float(param[2:])
                except ValueError:
                    quality = 0.0
        if quality > 0:  # q=0 表示不接受该语言
            parsed.append((quality, tag))
    parsed.sort(key=lambda item: item[0], reverse=True)
    return parsed


def pick_locale(accept_language: Optional[str]) -> str:
    """从 `Accept-Language` 里挑一个已有目录的 locale，找不到回退 `en`。

    只做**精确匹配**（大小写不敏感），不做 `zh` → `zh-CN` 这种子标签回退：Gradio
    前端对 `web_config.*` 这类自定义 key 也只在 locale 精确命中时才用该语言的目录，
    否则回退 `en`；服务端跟随同一规则，返回的消息语言才和界面文案一致。
    """
    by_lower = {code.lower(): code for code in load_catalogs()}
    for _quality, tag in _parse_accept_language(accept_language or ""):
        matched = by_lower.get(tag.lower())
        if matched is not None:
            return matched
    return DEFAULT_LOCALE


def _lookup(catalog: Dict[str, Any], key: str) -> Optional[str]:
    node: Any = catalog
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, str) else None


def translate(key: str, locale: str = DEFAULT_LOCALE, **params: Any) -> str:
    """取 `locale` 目录里的点分 `key`，缺失时回退 `en`，再缺失就原样返回 key。

    `{name}` 占位符用 `params` 里的同名值手工替换（不用 `str.format`：翻译串里出现
    字面量花括号时 `format` 会抛，手工替换不会；漏配的占位符会原样留在结果里，由
    key/占位符对齐测试兜底）。
    """
    text = _lookup(load_catalogs().get(locale, {}), key)
    if text is None and locale != DEFAULT_LOCALE:
        text = _lookup(build_en_catalog(), key)
    if text is None:
        return key
    for name, value in params.items():
        text = text.replace("{" + name + "}", str(value))
    return text


def build_i18n() -> "gr.I18n":
    """构造 `gr.I18n` 实例，交给 `demo.launch(i18n=...)`。"""
    import gradio as gr

    return gr.I18n(**load_catalogs())


CLI_LOCALE_ENV = "IOPAINT_LOCALE"
# CLI 没有浏览器语言可用，按 gettext / POSIX 的惯例读环境变量
_CLI_LOCALE_ENV_VARS = ("LC_ALL", "LC_MESSAGES", "LANG")


def _normalize_locale_tag(raw: Optional[str]) -> Optional[str]:
    """`zh_CN.UTF-8` / `zh-CN` / `zh_CN@euro` → `zh-CN`；`C` / `POSIX` / 空 → None。"""
    tag = (raw or "").strip()
    if not tag:
        return None
    tag = tag.split("@")[0].split(".")[0].replace("_", "-")
    if not tag or tag.lower() in ("c", "posix"):
        return None
    return tag


def _match_locale_tag(tag: str) -> Optional[str]:
    """精确匹配已有目录（大小写不敏感）；只写语言时命中唯一一门该语言的目录。"""
    by_lower = {code.lower(): code for code in load_catalogs()}
    matched = by_lower.get(tag.lower())
    if matched is not None:
        return matched
    language = tag.lower().split("-")[0]
    same_language = sorted(
        code for code in by_lower.values() if code.lower().split("-")[0] == language
    )
    return same_language[0] if len(same_language) == 1 else None


def resolve_cli_locale() -> str:
    """CLI 语言：`IOPAINT_LOCALE`（显式指定，认不出就回退 `en`）→ `LC_ALL` →
    `LC_MESSAGES` → `LANG` → `en`。

    `IOPAINT_LOCALE` 和系统变量里的空值都视为未设置。`C` / `POSIX` 直接定成 `en`
    并且不再往下找（与 POSIX 一致：`LC_ALL=C` 会压过后面的 `LANG`）；系统变量里
    `zh_CN.UTF-8` 归一化成 `zh-CN` 精确命中，其余认不出的 locale 继续看下一个变量。
    """
    explicit = os.environ.get(CLI_LOCALE_ENV, "").strip()
    if explicit:
        tag = _normalize_locale_tag(explicit)
        return (_match_locale_tag(tag) if tag else None) or DEFAULT_LOCALE
    for env in _CLI_LOCALE_ENV_VARS:
        raw = os.environ.get(env, "").strip()
        if not raw:
            continue
        tag = _normalize_locale_tag(raw)
        if tag is None:  # C / POSIX：显式要求 C locale，输出英文
            return DEFAULT_LOCALE
        matched = _match_locale_tag(tag)
        if matched is not None:
            return matched
    return DEFAULT_LOCALE


def cli_text(key: str, **params: Any) -> str:
    """按当前 CLI 语言取 `cli.*` 文案（帮助 / 报错）。"""
    return translate(key, resolve_cli_locale(), **params)
