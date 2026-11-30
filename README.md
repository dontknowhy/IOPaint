<h1 align="center">IOPaint</h1>
<p align="center">A free and open-source inpainting & outpainting tool powered by SOTA AI model.</p>

<p align="center">
  <a href="https://github.com/dontknowhy/IOPaint">
    <img alt="total download" src="https://pepy.tech/badge/iopaint" />
  </a>
  <a href="https://pypi.org/project/iopaint">
    <img alt="version" src="https://img.shields.io/pypi/v/iopaint" />
  </a>
  <a href="https://pypi.org/project/iopaint">
    <img alt="python version" src="https://img.shields.io/pypi/pyversions/iopaint" />
  </a>
  <a href="https://huggingface.co/spaces/Sanster/iopaint-lama">
    <img alt="HuggingFace Spaces" src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Spaces-blue" />
  </a>
  <a href="https://colab.research.google.com/drive/1TKVlDZiE3MIZnAUMpv2t_S4hLr6TUY1d?usp=sharing">
    <img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg" />
  </a>
  <a href="https://github.com/dontknowhy/IOPaint/blob/main/LICENSE">
    <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-blue" />
  </a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/webui.jpg" alt="IOPaint web UI" width="860" />
</p>

|Erase objects|Remove watermarks|
|-----|----|
|<img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/unwant_object.jpg" width="190"> <img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/unwant_object_clean.jpg" width="190">|<img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/watermark.jpg" width="190"> <img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/watermark_cleanup.jpg" width="190">|

|Restore old photos|Clean manga scans|
|-----|----|
|<img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/old_photo.jpg" width="190"> <img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/old_photo_clean.jpg" width="190">|<img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/manga.png" width="190"> <img src="https://raw.githubusercontent.com/dontknowhy/IOPaint/main/assets/manga_clean.png" width="190">|

<sub>Left: input · Right: result</sub>

## Features

- Completely free and open-source, fully self-hosted, support CPU & GPU & Apple Silicon
- [Windows 1-Click Installer](https://www.iopaint.com/install/windows_1click_installer)
- [OptiClean](https://apps.apple.com/ca/app/opticlean/id6452387177): macOS & iOS App for object erase
- Supports various AI [models](https://www.iopaint.com/models) to perform erase, inpainting or outpainting task.
  - [Erase models](https://www.iopaint.com/models#erase-models): LaMa / AnimeLaMa, LDM, ZITS, MAT, FcF, Manga, MIGAN and OpenCV2. These models can be used to remove unwanted object, defect, watermarks, people from image.
  - Diffusion models: These models can be used to replace objects or perform outpainting. Some popular used models include:
    - [runwayml/stable-diffusion-inpainting](https://huggingface.co/runwayml/stable-diffusion-inpainting)
    - [diffusers/stable-diffusion-xl-1.0-inpainting-0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1)
    - [Uminosachi/realisticVisionV51_v51VAE-inpainting](https://huggingface.co/Uminosachi/realisticVisionV51_v51VAE-inpainting)
    - [redstonehero/dreamshaper-inpainting](https://huggingface.co/redstonehero/dreamshaper-inpainting)
    - [Sanster/anything-4.0-inpainting](https://huggingface.co/Sanster/anything-4.0-inpainting)
    - [RunDiffusion/Juggernaut-XI-v11](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11)
    - [SG161222/RealVisXL_V5.0](https://huggingface.co/SG161222/RealVisXL_V5.0)
    - [eienmojiki/Anything-XL](https://huggingface.co/eienmojiki/Anything-XL)
    - [PowerPaint](https://www.iopaint.com/models/diffusion/powerpaint)
    - [Sanster/AnyText](https://huggingface.co/Sanster/AnyText)
    - [Fantasy-Studio/Paint-by-Example](https://huggingface.co/Fantasy-Studio/Paint-by-Example)
    - ControlNet and BrushNet are supported in the diffusion model settings.
- [Plugins](https://www.iopaint.com/plugins):
  - [Segment Anything](https://iopaint.com/plugins/interactive_seg): Accurate and fast Interactive Object Segmentation, with SAM, SAM 2 and MobileSAM checkpoints.
  - [RemoveBG](https://iopaint.com/plugins/rembg): Remove image background or generate masks for foreground objects, with RMBG-1.4, RMBG-2.0 and rembg models.
  - [Anime Segmentation](https://iopaint.com/plugins/anime_seg): Similar to RemoveBG, the model is specifically trained for anime images.
  - [RealESRGAN](https://iopaint.com/plugins/RealESRGAN): Super Resolution
  - [GFPGAN](https://iopaint.com/plugins/GFPGAN): Face Restoration
  - [RestoreFormer](https://iopaint.com/plugins/RestoreFormer): Face Restoration
- [FileManager](https://iopaint.com/file_manager): Browse your pictures conveniently and save them directly to the output directory.
- Editor: brush and mask tools (paint, expand, shrink, reverse, clear), undo/redo, crop, outpainting (extender), copy/paste, zoom/pan, a shortcut sheet, and touch / trackpad gesture support.
- English and Chinese UI; the language can be switched in `Settings → General → Language`.

## Quick Start

### Using Conda (Recommended)

```bash
git clone https://github.com/dontknowhy/IOPaint.git
cd IOPaint
bash scripts/setup_conda.sh
conda activate iopaint
iopaint start --model=lama --device=cuda --port=8080
```

Use `--device=cpu` if you do not have a CUDA-capable GPU, or `--device=mps` on Apple Silicon.

### Using pip

IOPaint provides a convenient webui for using the latest AI models to edit your images.
You can install and start IOPaint easily by running following command:

```bash
# In order to use GPU, install the CUDA 12.6 build of PyTorch first.
# The repo pins torch 2.14.1 / torchvision 0.29.1 (cu126):
# pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

pip3 install iopaint
iopaint start --model=lama --device=cpu --port=8080
```

That's it, you can start using IOPaint by visiting http://localhost:8080 in your web browser.

To install this checkout instead of the PyPI release, run `pip3 install -e .` from the repository root.

All models will be downloaded automatically at startup. If you want to change the download directory, you can add `--model-dir`. More documentation can be found [here](https://www.iopaint.com/install/download_model)

You can see other supported models at [here](https://www.iopaint.com/models) and how to use local sd ckpt/safetensors file at [here](https://www.iopaint.com/models#load-ckptsafetensors).

`iopaint list` prints the models already available in the model directory, and `iopaint download --model <hf-id>` can download one explicitly.

### Plugins

Plugin dependencies are not part of `requirements.txt`. Install them once, then start with the plugin flags you need:

```bash
iopaint install-plugins-packages
iopaint start --enable-interactive-seg --interactive-seg-device=cuda
```

You can view the commands to enable plugins by using `iopaint start --help`.
More demonstrations of the Plugin can be seen [here](https://www.iopaint.com/plugins)

### Batch processing

You can also use IOPaint in the command line to batch process images:

```bash
iopaint run --model=lama --device=cpu \
--image=/path/to/image_folder \
--mask=/path/to/mask_folder \
--output=output_dir
```

`--image` is the folder containing input images, `--mask` is the folder containing corresponding mask images.
When `--mask` is a path to a mask file, all images will be processed using this mask.
Add `--concat` to write the input, mask and result side by side.

### Configuration

`iopaint start --help` lists every option. A few useful groups:

- **Device**: `--device cpu|cuda|mps`, `--device cuda:1` or `--device cuda --gpu-id 1`.
- **Memory**: `--low-mem` (attention slicing + VAE tiling), `--cpu-offload`, `--no-half`, `--force-fp16`.
- **Speed**: `--torch-compile` compiles the diffusion UNet on GPUs with CUDA compute capability 7.0+ (Volta/Turing or newer); `--hd-strategy-crop-margin`, `--hd-strategy-crop-merge` and `--dynamic-context <json>` control how high-resolution images are cropped.
- **Editing**: `--revision-cache-mb` (default 512; `0` disables) keeps canonical pixels in memory so later edits and exports do not re-upload the image; `--stateless-lossless` makes every `/inpaint` response lossless (PNG or WebP, see `--wire-format`), so client-side round trips do not accumulate JPEG loss, at the cost of extra encoding time and larger responses.
- **Export**: `/api/v1/export` supports JPEG, PNG, WebP, BMP and TIFF. Use `--export-format`, `--export-quality`, `--export-subsampling` and `--export-mode dct_patch|full` to control the encoder.
- **Files**: `--input` opens an image or directory in the web UI, `--mask-dir` exposes a mask directory to the FileManager, and `--output-dir` sets where results are saved.

## Development

### Setup

```bash
git clone https://github.com/dontknowhy/IOPaint.git
cd IOPaint
bash scripts/setup_conda.sh
conda activate iopaint
```

### Frontend

Install [nodejs](https://nodejs.org/en) (the repo pins Node in `web_app/.nvmrc`), then install the frontend dependencies.

```bash
cd web_app
npm install
npm run build
cd ..
rm -rf iopaint/web_app && cp -r web_app/dist iopaint/web_app
```

`iopaint/web_app` is the build output and gitignored, so copy the *contents* of `dist` into it. Copying the `dist` directory itself nests it one level too deep and `/` returns 404.

`.env.local` is committed with the default backend address; edit it if your backend is not on `127.0.0.1:8080`.
```
VITE_BACKEND=http://127.0.0.1:8080
```

Start front-end development environment
```bash
cd web_app
npm run dev
```

Install back-end requirements and start backend service
```bash
pip install -r requirements.txt
python3 main.py start --model lama --port 8080
```

Then you can visit `http://localhost:5173/` for development.
The frontend code will automatically update after being modified,
but the backend needs to restart the service after modifying the python code.

### Tests

```bash
bash scripts/check.sh
```

This runs frontend lint, unit tests and build, copies the built UI into `iopaint/web_app`, then runs the fast pytest suite (`-m "not slow"`) and the new-code-only mypy check. Slow, weight-heavy tests are run separately with `pytest -m slow`.
