import os
from typing import List

INSTRUCT_PIX2PIX_NAME = "timbrooks/instruct-pix2pix"
KANDINSKY22_NAME = "kandinsky-community/kandinsky-2-2-decoder-inpaint"
POWERPAINT_NAME = "Sanster/PowerPaint-V1-stable-diffusion-inpainting"
ANYTEXT_NAME = "Sanster/AnyText"
MOEBIUS_NAME = "hustvl/Moebius"

DIFFUSERS_SD_CLASS_NAME = "StableDiffusionPipeline"
DIFFUSERS_SD_INPAINT_CLASS_NAME = "StableDiffusionInpaintPipeline"
DIFFUSERS_SDXL_CLASS_NAME = "StableDiffusionXLPipeline"
DIFFUSERS_SDXL_INPAINT_CLASS_NAME = "StableDiffusionXLInpaintPipeline"

MPS_UNSUPPORT_MODELS = [
    "lama",
    "ldm",
    "zits",
    "mat",
    "fcf",
    "cv2",
    "manga",
]

DEFAULT_MODEL = "lama"

# 插件名（= 各插件类的 name）。放在 const 里是为了 api.py / plugins/__init__.py
# 不必为了拼这几个字符串就 import 插件模块（那会拖 timm/rembg 进来）。
REMOVE_BG_NAME = "RemoveBG"
REALESRGAN_NAME = "RealESRGAN"
INTERACTIVE_SEG_NAME = "InteractiveSeg"

AVAILABLE_MODELS = ["lama", "ldm", "zits", "mat", "fcf", "manga", "cv2", "migan", MOEBIUS_NAME]
DIFFUSION_MODELS = [
    "runwayml/stable-diffusion-inpainting",
    "Uminosachi/realisticVisionV51_v51VAE-inpainting",
    "redstonehero/dreamshaper-inpainting",
    "Sanster/anything-4.0-inpainting",
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "Fantasy-Studio/Paint-by-Example",
    "RunDiffusion/Juggernaut-XI-v11",
    "SG161222/RealVisXL_V5.0",
    "eienmojiki/Anything-XL",
    POWERPAINT_NAME,
    ANYTEXT_NAME,
]

NO_HALF_HELP = """
Using full precision(fp32) model.
If your diffusion model generate result is always black or green, use this argument.
"""

FORCE_FP16_HELP = """
Load diffusion models in half precision(fp16) even on GPUs where fp16 is slower
(e.g. Pascal). Useful to fit large models (SDXL, PowerPaint V2) that do not fit in
fp32 on a small card. `--no-half` wins if both are set.
"""

CPU_OFFLOAD_HELP = """
Offloads diffusion model's weight to CPU RAM, significantly reducing vRAM usage.
"""

LOW_MEM_HELP = "Enable attention slicing and vae tiling to save memory."

TORCH_COMPILE_HELP = """
Compile the diffusion UNet with torch.compile. Requires a CUDA GPU with compute
capability >= 7.0 (Triton); the first inference is slower while the graph is built.
Only plain SD/SDXL models are supported; ControlNet/BrushNet/PowerPaint/LCM LoRA fall
back to eager. Ignored with --cpu-offload.
"""

DISABLE_NSFW_HELP = """
Disable NSFW checker for diffusion model.
"""

CPU_TEXTENCODER_HELP = """
Run diffusion models text encoder on CPU to reduce vRAM usage.
"""

GPU_ID_HELP = """
Which GPU to use when device=cuda (0-based index). Same as `--device cuda:N`.
Defaults to the first visible GPU, or the value of the IOPaint_GPU env var.
If loading runs out of VRAM, IOPaint automatically retries on a GPU with more
headroom, then falls back to CPU, and reports it in terminal and WebUI.
"""

HD_STRATEGY_CROP_MARGIN_HELP = """
Pixel margin added around the mask bounding box when hd_strategy=Crop. Applies to
both erase models (lama/mat/...) and diffusion models (SD/SDXL/...). Larger gives
more surrounding context to the model at the cost of more VRAM/time.
"""

SD_CONTROLNET_CHOICES: List[str] = [
    "lllyasviel/control_v11p_sd15_canny",
    # "lllyasviel/control_v11p_sd15_seg",
    "lllyasviel/control_v11p_sd15_openpose",
    "lllyasviel/control_v11p_sd15_inpaint",
    "lllyasviel/control_v11f1p_sd15_depth",
]

SD_BRUSHNET_CHOICES: List[str] = [
    "Sanster/brushnet_random_mask",
    "Sanster/brushnet_segmentation_mask",
]

SD2_CONTROLNET_CHOICES = [
    "thibaud/controlnet-sd21-canny-diffusers",
    "thibaud/controlnet-sd21-depth-diffusers",
    "thibaud/controlnet-sd21-openpose-diffusers",
]

SDXL_CONTROLNET_CHOICES = [
    "thibaud/controlnet-openpose-sdxl-1.0",
    "destitech/controlnet-inpaint-dreamer-sdxl",
    "diffusers/controlnet-canny-sdxl-1.0",
    "diffusers/controlnet-canny-sdxl-1.0-mid",
    "diffusers/controlnet-canny-sdxl-1.0-small",
    "diffusers/controlnet-depth-sdxl-1.0",
    "diffusers/controlnet-depth-sdxl-1.0-mid",
    "diffusers/controlnet-depth-sdxl-1.0-small",
]

SDXL_BRUSHNET_CHOICES = [
    "Regulus0725/random_mask_brushnet_ckpt_sdxl_regulus_v1"
]

LOCAL_FILES_ONLY_HELP = """
When loading diffusion models, using local files only, not connect to HuggingFace server.
"""

DEFAULT_MODEL_DIR = os.path.abspath(
    os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache"))
)

MODEL_DIR_HELP = f"""
Model download directory (by setting XDG_CACHE_HOME environment variable), by default model download to {DEFAULT_MODEL_DIR}
"""

OUTPUT_DIR_HELP = """
Result images will be saved to output directory automatically.
"""

MASK_DIR_HELP = """
You can view masks in FileManager
"""

INPUT_HELP = """
If input is image, it will be loaded by default.
If input is directory, you can browse and select image in file manager.
"""

GUI_HELP = """
Launch Lama Cleaner as desktop app
"""

QUALITY_HELP = """
Quality of image encoding, 0-100. Default is 95, higher quality will generate larger file size.
"""

EXPORT_FORCE_HELP = """
Force /api/v1/export to ignore the request's format/quality/subsampling/export_mode
and use the export_* settings from config.json. JPEG DCT patch is disabled because
the source quantization tables no longer match the forced quality.
"""

EXPORT_FORMAT_HELP = """
Forced export format when export_force=true: jpeg/jpg, png, webp, bmp or tiff
(tif is accepted as an alias). Empty means keep the source image format.
"""

EXPORT_QUALITY_HELP = """
Export quality (1-100) for JPEG/WebP. It is the fallback when the request does
not set quality, and the enforced value when export_force=true.
"""

EXPORT_SUBSAMPLING_HELP = """
JPEG chroma subsampling for export: 444 / 420 / keep (keep = reuse the source
JPEG sampling). Fallback when the request does not set it; enforced when
export_force=true.
"""

EXPORT_MODE_HELP = """
JPEG export mode: dct_patch (patch changed DCT blocks losslessly) or full.
Ignored when export_force=true, which always re-encodes the full image because
the source quantization tables no longer match the forced quality.
"""

EXPORT_PNG_COMPRESS_LEVEL_HELP = """
PNG zlib compression level 0-9. Lossless: higher levels make smaller files but
take longer to encode. Default 1 matches the WebUI response path.
"""

EXPORT_WEBP_LOSSLESS_HELP = """
Encode WebP exports losslessly (default). Only read when export_force=true;
non-forced exports stay lossless. Disable it to let export_quality control the
lossy WebP compression ratio.
"""

INTERACTIVE_SEG_HELP = "Enable interactive segmentation using Segment Anything."
INTERACTIVE_SEG_MODEL_HELP = "Model size: mobile_sam < vit_b < vit_l < vit_h. Bigger model size means better segmentation but slower speed."
REMOVE_BG_HELP = "Enable remove background plugin."
REMOVE_BG_DEVICE_HELP = "Device for remove background plugin. 'cuda' only supports briaai models(briaai/RMBG-1.4 and briaai/RMBG-2.0)"
ANIMESEG_HELP = "Enable anime segmentation plugin. Always run on CPU"
REALESRGAN_HELP = "Enable realesrgan super resolution"
GFPGAN_HELP = "Enable GFPGAN face restore. To also enhance background, use with --enable-realesrgan"
RESTOREFORMER_HELP = "Enable RestoreFormer face restore. To also enhance background, use with --enable-realesrgan"
GIF_HELP = "Enable GIF plugin. Make GIF to compare original and cleaned image"

INBROWSER_HELP = "Automatically launch IOPaint in a new tab on the default browser"
