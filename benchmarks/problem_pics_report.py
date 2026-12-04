"""问题样本的 mask 膨胀 / 复杂度复核报告（本地，不进 CI）。

针对 `~/problem-pics.md` 里列出的样本，逐个跑两种 mask 覆盖方式：

- `dilate=2`：`InpaintRequest.mask_dilate` 的默认值；
- `dilate=10`：强制把 mask 外扩 10px，确认半透明残影/毛发边缘的漏覆盖。

两者都用 `DynamicContextConfig(alpha=0.5, high_pad=256)` 让复杂度决定 pad
（`max_pad` 保持 512 作守卫；alpha 项最多到 192，高档落到 256），并输出
「原图 / 修复前 `*_cleanup.png` / dilate=2 / dilate=10」的局部放大对比图，
方便看黑色污垢伪影和衔接处。

```bash
conda run -n iopaint python benchmarks/problem_pics_report.py \
  --stems-file ~/problem-pics.md --out-dir ~/下载/problem-report
```

`--stems-file` 每行取第一个空白分隔的词作为样本名（允许 `xxx.png # 备注`），
扩展名会被去掉；样本图与 `*_mask.png` 在 `--sample-dir` 下按常见扩展名查找。
"""

import argparse
import html
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger  # noqa: E402

from benchmarks.dynamic_context_ab import psnr  # noqa: E402
from iopaint.helper import boxes_from_mask, dilate_mask  # noqa: E402
from iopaint.model import models  # noqa: E402
from iopaint.model.helper.dynamic_context import decide_context  # noqa: E402
from iopaint.schema import (  # noqa: E402
    DynamicContextConfig,
    HDStrategy,
    InpaintRequest,
)

IMAGE_EXTS = (".png", ".jpeg", ".jpg", ".webp", ".bmp")


def parse_stems(path: Path) -> List[str]:
    stems: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        token = line.split("#", 1)[0].strip()
        if not token:
            continue
        name = token.split()[0]
        for ext in IMAGE_EXTS:
            if name.lower().endswith(ext):
                name = name[: -len(ext)]
                break
        stems.append(name)
    return stems


def find_files(sample_dir: Path, stem: str) -> Tuple[Path, Path, Optional[Path]]:
    candidates = [sample_dir / stem] + [sample_dir / (stem + ext) for ext in IMAGE_EXTS]
    image = next((c for c in candidates if c.is_file()), None)
    mask = sample_dir / (stem + "_mask.png")
    cleanup = sample_dir / (stem + "_cleanup.png")
    if image is None:
        raise SystemExit(f"missing image for {stem} in {sample_dir}")
    if not mask.is_file():
        raise SystemExit(f"missing mask for {stem}: {mask}")
    return image, mask, cleanup if cleanup.is_file() else None


def load(image_path: Path, mask_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise SystemExit(f"cannot decode {image_path} / {mask_path}")
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(
            mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return image, (mask >= 127).astype(np.uint8) * 255


def mask_box(mask: np.ndarray, margin: int) -> Tuple[int, int, int, int]:
    boxes = boxes_from_mask(mask)
    x1 = min(int(box[0]) for box in boxes)
    y1 = min(int(box[1]) for box in boxes)
    x2 = max(int(box[2]) for box in boxes)
    y2 = max(int(box[3]) for box in boxes)
    height, width = mask.shape[:2]
    return (
        max(0, x1 - margin),
        max(0, y1 - margin),
        min(width, x2 + margin),
        min(height, y2 + margin),
    )


def zoom(crop: np.ndarray, max_side: int, min_side: int = 420) -> np.ndarray:
    height, width = crop.shape[:2]
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        return cv2.resize(
            crop,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    if min(height, width) >= min_side:
        return crop
    scale = min_side / min(height, width)
    return cv2.resize(
        crop,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_NEAREST,
    )


def label(panel: np.ndarray, text: str) -> np.ndarray:
    bar = np.zeros((28, panel.shape[1], 3), np.uint8)
    cv2.putText(
        bar,
        text,
        (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, panel])


def outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    drawn = image.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(drawn, contours, -1, (0, 0, 255), 2)
    return drawn


def run_case(
    model,
    image: np.ndarray,
    mask: np.ndarray,
    cfg: DynamicContextConfig,
) -> Tuple[np.ndarray, List[dict], float]:
    """返回 (结果, 每个轮廓的决策日志, 耗时)；日志里的 seam_score 取最大值。"""
    request = InpaintRequest(hd_strategy=HDStrategy.DYNAMIC, dynamic_context=cfg)
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    records: List[dict] = []

    def sink(message) -> None:
        text = message.record["message"]
        if text.startswith("dynamic_context "):
            records.append(json.loads(text[len("dynamic_context ") :]))

    handler = logger.add(sink, level="INFO")
    try:
        started = time.perf_counter()
        result = model(rgb, mask, request)
        elapsed = time.perf_counter() - started
    finally:
        logger.remove(handler)
    return result, records, elapsed


def decision_of(
    image: np.ndarray, mask: np.ndarray, cfg: DynamicContextConfig
) -> Dict[str, object]:
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    decisions = [
        decide_context(rgb, mask, box, cfg) for box in boxes_from_mask(mask)
    ]
    complexity = max((d.complexity for d in decisions), default=0.0)
    return {
        "complexity": round(complexity, 4),
        "tier": "low"
        if complexity < cfg.complexity_low
        else "high"
        if complexity > cfg.complexity_high
        else "mid",
        "pads": [d.pad for d in decisions],
        "geometry_pads": [d.geometry_pad for d in decisions],
        "dynamic_pads": [d.dynamic_pad for d in decisions],
        "flags": [list(d.flags) for d in decisions],
    }


def build_panel(
    source: np.ndarray,
    mask: np.ndarray,
    cleanup: Optional[np.ndarray],
    results: Dict[int, np.ndarray],
    box: Tuple[int, int, int, int],
    max_side: int,
) -> np.ndarray:
    left, top, right, bottom = box
    panels = [
        label(
            zoom(outline(source, mask)[top:bottom, left:right], max_side),
            "source (red = mask)",
        )
    ]
    if cleanup is not None:
        panels.append(
            label(zoom(cleanup[top:bottom, left:right], max_side), "before (cleanup)")
        )
    for dilate, result in sorted(results.items()):
        panels.append(
            label(zoom(result[top:bottom, left:right], max_side), f"after dilate={dilate}")
        )
    height = max(p.shape[0] for p in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] < height:
            pad = np.zeros((height - panel.shape[0], panel.shape[1], 3), np.uint8)
            panel = np.vstack([panel, pad])
        padded.append(panel)
    sep = np.full((height, 6, 3), 40, np.uint8)
    row: List[np.ndarray] = []
    for index, panel in enumerate(padded):
        if index:
            row.append(sep)
        row.append(panel)
    return np.hstack(row)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>问题样本：mask 膨胀与复杂度复核</title>
<style>
:root { color-scheme: light dark; }
body { margin: 0 auto; max-width: 1600px; padding: 24px; font: 15px/1.5 system-ui, sans-serif; }
h1 { font-size: 20px; }
table { border-collapse: collapse; margin: 0 0 24px; font-size: 13px; }
th, td { border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
  padding: 4px 10px; text-align: left; }
figure { margin: 0 0 28px; }
figure img { width: 100%; height: auto; display: block; }
figcaption { font-size: 13px; opacity: .75; padding-top: 4px; }
</style>
</head>
<body>
<h1>问题样本：mask 膨胀与复杂度复核</h1>
__TABLE__
__FIGURES__
</body>
</html>
'''


def write_html(out_dir: Path, rows: List[dict]) -> None:
    header = (
        "<tr><th>样本</th><th>尺寸</th><th>面积比</th>"
        "<th>复杂度 d2</th><th>pad d2</th><th>复杂度 d10</th><th>pad d10</th>"
        "<th>接缝 d2</th><th>接缝 d10</th></tr>"
    )
    body = []
    figures = []
    for row in rows:
        d2, d10 = row["dilate2"], row["dilate10"]
        body.append(
            "<tr>"
            f"<td>{html.escape(row['stem'])}</td>"
            f"<td>{row['size'][1]}×{row['size'][0]}</td>"
            f"<td>{row['area_ratio']:.4f}</td>"
            f"<td>{d2['complexity']:.3f} ({d2['tier']})</td>"
            f"<td>{d2['pads']}</td>"
            f"<td>{d10['complexity']:.3f} ({d10['tier']})</td>"
            f"<td>{d10['pads']}</td>"
            f"<td>{d2['seam']}</td>"
            f"<td>{d10['seam']}</td>"
            "</tr>"
        )
        figures.append(
            f'<figure><img src="{html.escape(row["panel"])}" alt="{html.escape(row["stem"])}">'
            f'<figcaption>{html.escape(row["stem"])} · 原图 → 修复前 → dilate=2 → dilate=10</figcaption>'
            "</figure>"
        )
    page = (
        HTML_TEMPLATE.replace("__TABLE__", f"<table>{header}{''.join(body)}</table>")
        .replace("__FIGURES__", "".join(figures))
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path("~/下载").expanduser())
    parser.add_argument("--stems-file", type=Path, default=Path("~/problem-pics.md").expanduser())
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", default="lama")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dilates", default="2,10")
    parser.add_argument("--margin", type=int, default=140)
    parser.add_argument("--max-display", type=int, default=900)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--high-pad", type=int, default=256)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.sample_dir / "problem-report")
    out_dir.mkdir(parents=True, exist_ok=True)
    dilates = [int(v) for v in args.dilates.split(",") if v.strip()]
    stems = parse_stems(args.stems_file)
    cfg = DynamicContextConfig(alpha=args.alpha, high_pad=args.high_pad)
    model = models[args.model](args.device)

    warm = np.zeros((512, 512, 3), np.uint8)
    warm_mask = np.zeros((512, 512), np.uint8)
    warm_mask[200:312, 200:312] = 255
    model(
        np.ascontiguousarray(warm[:, :, ::-1]),
        warm_mask,
        InpaintRequest(
            hd_strategy=HDStrategy.DYNAMIC,
            dynamic_context=DynamicContextConfig(force_pad=128),
        ),
    )

    rows: List[dict] = []
    for index, stem in enumerate(stems, start=1):
        image_path, mask_path, cleanup_path = find_files(args.sample_dir, stem)
        image, mask = load(image_path, mask_path)
        cleanup = cv2.imread(str(cleanup_path)) if cleanup_path else None
        box = mask_box(mask, args.margin)
        row: dict = {
            "stem": stem,
            "image": str(image_path),
            "size": list(image.shape[:2]),
        }
        results: Dict[int, np.ndarray] = {}
        for dilate in dilates:
            grown = dilate_mask(mask, dilate)
            row[f"area_ratio"] = round(float((grown >= 127).mean()), 5)
            decision = decision_of(image, grown, cfg)
            result, records, elapsed = run_case(model, image, grown, cfg)
            diff = np.abs(
                result.astype(np.int16) - image.astype(np.int16)
            )
            mask_pixels = grown >= 127
            row[f"dilate{dilate}"] = {
                **decision,
                "time_s": round(elapsed, 3),
                "outside_mae": round(float(diff[~mask_pixels].mean()), 3),
                "seams": [r.get("seam_score") for r in records],
                "seam_reruns": sum(1 for r in records if r.get("seam_rerun")),
                "seam": max((r.get("seam_score") or 0.0) for r in records)
                if records
                else None,
            }
            results[dilate] = result
            record = json.dumps(row[f"dilate{dilate}"], ensure_ascii=False)
            print(f"[{index}/{len(stems)}] {stem} dilate={dilate} {record}")
        if cleanup is not None and cleanup.shape == image.shape:
            for dilate in dilates:
                grow = dilate_mask(mask, dilate) >= 127
                row[f"dilate{dilate}"]["psnr_vs_cleanup"] = psnr(
                    cleanup, results[dilate]
                )
                row[f"dilate{dilate}"]["mae_vs_cleanup_in_mask"] = round(
                    float(
                        np.abs(
                            results[dilate].astype(np.int16)
                            - cleanup.astype(np.int16)
                        )[grow].mean()
                    ),
                    2,
                )
        panel = build_panel(image, mask, cleanup, results, box, args.max_display)
        panel_name = f"{index:02d}_{stem}.png"
        cv2.imwrite(str(out_dir / panel_name), panel)
        row["panel"] = panel_name
        rows.append(row)

    (out_dir / "report.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    write_html(out_dir, rows)
    print(f"open {out_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
