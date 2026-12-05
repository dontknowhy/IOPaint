"""Blind A/B page: LaMa alone vs LaMa plus the detail-transfer residual.

`detail_transfer.py` measures the transform with PSNR and high-pass energy, and
both are unusable as labels — PSNR always prefers the smooth answer, and high-pass
energy rises more when arbitrary texture is borrowed. This page collects the only
label that can settle the question: a human picking between the two results.

Every case is a hidden box or an existing mask, inpainted twice from the same
seed. The page shuffles A/B, hides which is which, and records the ring
statistics (`deficit`, `match`) next to the answer so the eventual gate can be
checked against real preferences instead of against GT.

Benchmark only — nothing under `iopaint/` imports this.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.detail_transfer import (  # noqa: E402
    DEFAULT_STEMS,
    BLOCK,
    FEATURE,
    gather,
    load_sample,
    match_offsets,
    pick_boxes,
    ring_and_hole,
    thumbnail,
    transfer,
)
from benchmarks.blind_padding_eval import display_crop, fit_for_display  # noqa: E402
from iopaint.model import models  # noqa: E402
from iopaint.schema import (  # noqa: E402
    DynamicContextConfig,
    HDStrategy,
    InpaintRequest,
)

LABELS = ("A", "B")
TRANSFER_KW: Dict[str, float] = dict(
    gain=2.0, block=16, sigma=1.2, max_amp=120.0, donor_margin=24
)


def discover_mask_stems(sample_dir: Path) -> List[str]:
    """Sample stems that ship a mask, sorted so a run is reproducible."""
    stems = []
    for path in sorted(sample_dir.glob("*_mask.png")):
        stem = path.name[: -len("_mask.png")]
        if any(
            (sample_dir / (stem + ext)).is_file()
            for ext in ("", ".png", ".jpeg", ".jpg")
        ):
            stems.append(stem)
    return stems


def hole_coverage(
    base: np.ndarray,
    mask: np.ndarray,
    offsets: List[Tuple[int, int, int, int]],
    *,
    scale: int = 4,
    block: int = BLOCK,
    donor_margin: int = 0,
) -> float:
    """Share of hole pixels that receive a donor residual at all.

    A thin mask has almost no room around it, so a large `donor_margin` can
    reject every candidate and leave the two options identical; this is what
    says whether a case can carry a preference at all.
    """
    weight = np.zeros(base.shape[:2], np.float32)
    window = cv2.createHanningWindow((block, block), cv2.CV_32F)
    half = block // 2
    height, width = base.shape[:2]
    known = mask < 127
    if donor_margin > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * donor_margin + 1, 2 * donor_margin + 1)
        )
        safe = cv2.erode(known.astype(np.uint8), kernel) > 0
    else:
        safe = known
    for hole_y, hole_x, src_y, src_x in offsets:
        y0, x0 = hole_y * scale - half, hole_x * scale - half
        my0, mx0 = src_y * scale - half, src_x * scale - half
        if min(y0, x0, my0, mx0) < 0:
            continue
        if y0 + block > height or x0 + block > width:
            continue
        if my0 + block > height or mx0 + block > width:
            continue
        if not safe[my0 : my0 + block, mx0 : mx0 + block].all():
            continue
        weight[y0 : y0 + block, x0 : x0 + block] += window
    hole = mask >= 127
    got = (weight > 1e-3) & hole
    return float(got.sum() / max(1, hole.sum()))


def ring_mask(mask: np.ndarray, ring_width: int) -> np.ndarray:
    known = mask < 127
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1)
    )
    return (cv2.dilate(known.astype(np.uint8), kernel) > 0) & known


def hole_deficit(base: np.ndarray, mask: np.ndarray, ring_width: int = 24) -> float:
    """Gradient energy inside the hole over the same on the ring.

    Near 0 means the model left a smooth patch where the ring has structure —
    something to restore. Near 1 means it already produced texture there.
    """
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 4.0)
    hole = mask >= 127
    ring = ring_mask(mask, ring_width)
    if not hole.any() or not ring.any():
        return float("nan")
    ref = float(mag[ring].mean())
    return float("nan") if ref <= 1e-6 else float(mag[hole].mean() / ref)


def match_quality(
    base: np.ndarray, mask: np.ndarray, *, scale: int = 4, sample: int = 1200
) -> float:
    """Median hole->ring feature distance over the ring's own spread.

    Small means the smoothed hole already resembles a ring patch, i.e. there is
    nothing distinctive left to add.
    """
    small = thumbnail(base, scale).astype(np.float32)
    hy, hx, ry, rx = ring_and_hole(thumbnail(mask, scale), 24, 2)
    if not len(hy) or not len(ry):
        return float("nan")
    if len(ry) > sample:
        take = np.linspace(0, len(ry) - 1, sample).astype(np.int64)
        ry, rx = ry[take], rx[take]
    ring_feat = gather(small, ry, rx, FEATURE)
    hole_feat = gather(small, hy, hx, FEATURE)
    ring_feat -= ring_feat.mean(axis=1, keepdims=True)
    hole_feat -= hole_feat.mean(axis=1, keepdims=True)
    dist = (
        (hole_feat * hole_feat).sum(axis=1)[:, None]
        + (ring_feat * ring_feat).sum(axis=1)[None, :]
        - 2.0 * (hole_feat @ ring_feat.T)
    )
    np.maximum(dist, 0.0, out=dist)
    spread = float(np.median(dist))
    return float("nan") if spread <= 1e-12 else float(np.median(dist.min(axis=1)) / spread)


def inpaint(model, image: np.ndarray, mask: np.ndarray, pad: int) -> np.ndarray:
    request = InpaintRequest(
        hd_strategy=HDStrategy.DYNAMIC,
        dynamic_context=DynamicContextConfig(force_pad=pad),
    )
    return model(np.ascontiguousarray(image[:, :, ::-1]), mask, request)


def outline_crop(crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    """Same crop with the mask drawn as a thin red contour, for orientation."""
    out = crop.copy()
    contours, _ = cv2.findContours(
        (mask_crop >= 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    return out


def build_case(
    model,
    image: np.ndarray,
    mask: np.ndarray,
    label: str,
    pad: int,
    margin: int,
    max_side: int,
    transfer_kw: Dict[str, float],
) -> Optional[dict]:
    if not (mask >= 127).any():
        return None
    lama = inpaint(model, image, mask, pad)
    offsets = match_offsets(lama, mask)
    detailed = transfer(lama, mask, offsets, **transfer_kw)

    l, t, r, b = display_crop(image, mask, margin)
    mask_crop = np.ascontiguousarray(mask[t:b, l:r])
    hole = mask >= 127

    def hp_std(region: np.ndarray) -> float:
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float((gray - cv2.GaussianBlur(gray, (0, 0), 1.5))[hole].std())

    # How much of the hole actually changed; below a threshold the two options
    # are the same picture and the case carries no information for a human.
    delta = np.abs(
        detailed[hole].astype(np.int16) - lama[hole].astype(np.int16)
    ).mean()
    return {
        "stem": label,
        "crops": {
            "source": fit_for_display(image[t:b, l:r], max_side),
            "outline": fit_for_display(outline_crop(image[t:b, l:r], mask_crop), max_side),
            "lama": fit_for_display(lama[t:b, l:r], max_side),
            "detail": fit_for_display(detailed[t:b, l:r], max_side),
        },
        "deficit": round(hole_deficit(lama, mask), 4),
        "match": round(match_quality(lama, mask), 4),
        "hp_lama": round(hp_std(lama), 2),
        "hp_detail": round(hp_std(detailed), 2),
        "delta": round(float(delta), 3),
        "cover": round(
            hole_coverage(lama, mask, offsets, donor_margin=transfer_kw["donor_margin"]),
            3,
        ),
        "offsets": len(offsets),
        "area_ratio": round(float((mask >= 127).mean()), 5),
    }


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detail transfer 盲评</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1180px; padding: 24px; font: 15px/1.5 system-ui, sans-serif; }
h1 { font-size: 20px; margin: 0 0 8px; }
.hint { opacity: .75; margin: 0 0 20px; }
.card { border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
  border-radius: 10px; padding: 12px 14px 14px; margin: 0 0 20px; }
.card h2 { font-size: 15px; margin: 0; }
.context { display: flex; gap: 10px; margin: 10px 0 0; }
.context figure { margin: 0; }
.context img { height: 100px; width: auto; display: block; border-radius: 6px;
  border: 1px solid color-mix(in srgb, currentColor 12%, transparent); }
.figures { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px; margin: 12px 0; }
.flicker { display: flex; gap: 10px; align-items: center; flex-wrap: wrap;
  font-size: 13px; margin: 12px 0 0; }
.flicker button { font: inherit; padding: 4px 12px; border-radius: 6px; cursor: pointer;
  border: 1px solid color-mix(in srgb, currentColor 30%, transparent);
  background: transparent; color: inherit; }
.flicker input[type=range] { width: 120px; vertical-align: middle; }
.flicker-note { font-family: ui-monospace, monospace; font-size: 15px; min-width: 1.2em; }
.stage { display: none; margin: 12px 0 0; }
.stage img { width: 100%; height: auto; display: block; border-radius: 6px;
  background: #8882; cursor: zoom-in; }
.card.flickering .figures { display: none; }
.card.flickering .stage { display: block; }
figure { margin: 0; }
figure img { width: 100%; height: auto; display: block; border-radius: 6px;
  background: #8882; cursor: zoom-in; }
figcaption { font-size: 13px; opacity: .75; padding-top: 5px; }
.choices { display: flex; gap: 8px; flex-wrap: wrap; }
.choices button { font: inherit; padding: 5px 16px; border-radius: 6px; cursor: pointer;
  border: 1px solid color-mix(in srgb, currentColor 30%, transparent);
  background: transparent; color: inherit; }
.choices button.chosen { background: #3b82f6; border-color: #3b82f6; color: #fff; }
footer { position: sticky; bottom: 0; padding: 12px 0; z-index: 2;
  background: color-mix(in srgb, Canvas 85%, transparent); backdrop-filter: blur(6px); }
footer button { font: inherit; padding: 6px 16px; border-radius: 6px; cursor: pointer; }
#progress { margin-left: 8px; font-size: 13px; opacity: .75; }
#report { white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 12px;
  border: 1px solid color-mix(in srgb, currentColor 18%, transparent); border-radius: 8px;
  padding: 12px; margin-top: 12px; display: none; }
#lightbox { position: fixed; inset: 0; display: none; align-items: center;
  justify-content: center; background: #000d; z-index: 10; cursor: zoom-out; }
#lightbox.open { display: flex; }
#lightbox img { max-width: 96vw; max-height: 94vh; }
@media (max-width: 760px) { .figures { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<h1>Detail transfer 盲评</h1>
<p class="hint">每张样本的 A / B 是同一块画面的两次重绘，其中一次额外补了周围的高频纹理，字母已打乱。
挑“更像这个场景、纹理更自然”的那张；如果两张都说得过去或都别扭，选“一样 / 都不行”或“两张都差”。
点图可放大，也可用「闪烁对比」快速切换 A/B 看纹理是否在动。</p>
__CARDS__
<footer>
  <button type="button" id="submit">提交并揭晓</button>
  <span id="progress">已评 0 / __TOTAL__</span>
  <button type="button" id="download" disabled>下载 answers.json</button>
</footer>
<pre id="report"></pre>
<div id="lightbox"><img alt=""></div>
<script>
const KEY = "detail-ab-eval-v1";
const KEYDATA = __KEYDATA__;
const choices = JSON.parse(localStorage.getItem(KEY) || "{}");
const total = __TOTAL__;
function paint() {
  document.querySelectorAll(".choices button").forEach((btn) => {
    const id = btn.dataset.case, value = btn.dataset.choice;
    btn.classList.toggle("chosen", choices[id] === value);
  });
  const done = Array.from({length: total}, (_, i) => choices[i]).filter(Boolean).length;
  document.getElementById("progress").textContent = `已评 ${done} / ${total}`;
}
document.querySelectorAll(".choices button").forEach((btn) => {
  btn.addEventListener("click", () => {
    choices[btn.dataset.case] = btn.dataset.choice;
    localStorage.setItem(KEY, JSON.stringify(choices));
    paint();
  });
});
paint();

let active = null;
document.querySelectorAll(".flicker").forEach((box) => {
  const card = box.closest(".card");
  const stage = card.querySelector(".stage img");
  const note = box.querySelector(".flicker-note");
  const play = box.querySelector(".play");
  const speed = box.querySelector(".speed");
  const index = Number(box.dataset.case);
  const labels = ["A", "B"];
  let position = 0;
  let handle = null;
  function show() {
    const label = labels[position % labels.length];
    stage.src = `images/${String(index).padStart(2, "0")}_${label}.png`;
    note.textContent = label;
  }
  function stop() {
    clearInterval(handle);
    handle = null;
    card.classList.remove("flickering");
    play.textContent = "⏵ 闪烁对比";
    if (active === stop) active = null;
  }
  function start() {
    if (active) active();
    active = stop;
    position = 0;
    show();
    card.classList.add("flickering");
    play.textContent = "⏸ 停止";
    handle = setInterval(() => { position += 1; show(); }, Number(speed.value));
  }
  play.addEventListener("click", () => (handle ? stop() : start()));
  speed.addEventListener("input", () => {
    if (!handle) return;
    clearInterval(handle);
    handle = setInterval(() => { position += 1; show(); }, Number(speed.value));
  });
});

const lightbox = document.getElementById("lightbox");
const lightboxImg = lightbox.querySelector("img");
document.querySelectorAll(".card img").forEach((img) => {
  img.addEventListener("click", () => {
    lightboxImg.src = img.src;
    lightbox.classList.add("open");
  });
});
lightbox.addEventListener("click", () => lightbox.classList.remove("open"));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") lightbox.classList.remove("open");
});

document.getElementById("submit").addEventListener("click", () => {
  const counts = {};
  const rows = ["#  detail A/B blind pass", "", "| # | sample | pick | transferred | deficit | match | cover |",
                "|---|---|---|---|---|---|---|"];
  KEYDATA.cases.forEach((item, index) => {
    const choice = choices[index] || "unrated";
    counts[choice] = (counts[choice] || 0) + 1;
    const transferred = (choice === "A" || choice === "B")
      ? (item.detail_label === choice ? "yes" : "no") : "-";
    rows.push(`| ${index + 1} | ${item.stem} | ${choice} | ${transferred} | `
      + `${item.deficit} | ${item.match} | ${item.cover} |`);
  });
  const payload = {choices, key: KEYDATA, counts};
  const report = document.getElementById("report");
  report.textContent = rows.join("\n") + "\n\n" + JSON.stringify(payload, null, 1);
  report.style.display = "block";
  const blob = new Blob([JSON.stringify(payload, null, 1)], {type: "application/json"});
  const link = document.getElementById("download");
  link.href = URL.createObjectURL(blob);
  link.download = "answers.json";
  link.disabled = false;
});
</script>
</body>
</html>
'''


def write_html(out_dir: Path, cases: List[dict], key: dict) -> None:
    cards = []
    for index, case in enumerate(cases):
        context = "".join(
            f'<figure><img src="images/{index:02d}_{name}.png" alt="{cap}">'
            f"<figcaption>{cap}</figcaption></figure>"
            for name, cap in (("source", "原图"), ("outline", "mask 位置（红框）"))
        )
        figures = "".join(
            f'<figure><img src="images/{index:02d}_{label}.png" alt="{label}">'
            f"<figcaption>{label}</figcaption></figure>"
            for label in LABELS
        )
        flicker = (
            '<div class="flicker" data-case="%d">'
            '<button type="button" class="play">⏵ 闪烁对比</button>'
            '<label>速度 <input type="range" class="speed" min="120" max="800" '
            'step="20" value="300"></label>'
            '<span class="flicker-note"></span>'
            "</div>"
            '<div class="stage"><img alt="flicker"></div>' % index
        )
        buttons = "".join(
            f'<button type="button" data-case="{index}" data-choice="{label}">{label}</button>'
            for label in LABELS
        )
        buttons += (
            f'<button type="button" data-case="{index}" data-choice="same">一样 / 看不出</button>'
            f'<button type="button" data-case="{index}" data-choice="bad">两张都差</button>'
        )
        cards.append(
            f'<section class="card" data-case="{index}">'
            f"<header><h2>样本 {index + 1}</h2></header>"
            f'<div class="context">{context}</div>'
            f'<div class="figures">{figures}</div>'
            f"{flicker}"
            f'<div class="choices" data-case="{index}">{buttons}</div>'
            f"</section>"
        )
    page = (
        HTML_TEMPLATE.replace("__CARDS__", "".join(cards))
        .replace("__TOTAL__", str(len(cases)))
        .replace("__KEYDATA__", json.dumps(key, ensure_ascii=False))
    )
    (out_dir / "index.html").write_text(page)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path.home() / "下载")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", default="lama")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pad", type=int, default=128)
    parser.add_argument("--margin", type=int, default=80)
    parser.add_argument("--max-display", type=int, default=900)
    parser.add_argument("--stems", nargs="*", default=None)
    parser.add_argument(
        "--real-masks",
        action="store_true",
        help=(
            "inpaint each sample's own <stem>_mask.png instead of hidden clean "
            "boxes, so the case sits where the feature would actually be used"
        ),
    )
    parser.add_argument(
        "--max-area",
        type=float,
        default=0.02,
        help="with --real-masks, skip masks covering more than this share of the image",
    )
    parser.add_argument("--boxes", type=int, default=2)
    parser.add_argument(
        "--per-stem",
        type=int,
        default=0,
        help="cases kept per sample; 0 uses --cases as a global cap",
    )
    parser.add_argument("--box-size", type=int, default=160)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.4,
        help=(
            "skip a case when the two results differ by less than this mean "
            "absolute value inside the hole; below it the pair reads as the "
            "same picture and the answer says nothing"
        ),
    )
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument(
        "--donor-margin",
        type=int,
        default=24,
        help=(
            "pixels a donor block must sit off the mask; 24 was calibrated on "
            "isolated boxes, but a thin real mask leaves no room for it"
        ),
    )
    parser.add_argument(
        "--min-cover",
        type=float,
        default=0.05,
        help=(
            "skip a case when the donor residual reaches less than this share "
            "of the hole; below it the two options are effectively the same"
        ),
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=2.0,
        help=(
            "amplitude on the borrowed residual; 2.0 lifts the hole's high-pass "
            "std by 1.39x on the sample set, which reads as added grain"
        ),
    )
    args = parser.parse_args()

    sample_dir = args.sample_dir.expanduser()
    out_dir = (args.out_dir or sample_dir / "detail-ab").expanduser()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    model = models[args.model](args.device)
    transfer_kw = dict(
        TRANSFER_KW, gain=args.gain, donor_margin=float(args.donor_margin)
    )
    warm = np.zeros((512, 512, 3), np.uint8)
    warm_mask = np.zeros((512, 512), np.uint8)
    warm_mask[200:312, 200:312] = 255
    inpaint(model, warm, warm_mask, 128)

    stems = args.stems or (
        discover_mask_stems(sample_dir) if args.real_masks else DEFAULT_STEMS
    )
    cases: List[dict] = []
    for stem in stems:
        loaded = load_sample(sample_dir, stem)
        if loaded is None:
            print(f"skip {stem}: no image")
            continue
        image, background_mask = loaded
        if args.real_masks:
            if not (background_mask >= 127).any():
                print(f"skip {stem}: no mask")
                continue
            if (background_mask >= 127).mean() > args.max_area:
                print(f"skip {stem}: mask too large")
                continue
            case = build_case(
                model, image, background_mask, stem, args.pad, args.margin,
                args.max_display, transfer_kw,
            )
            if case is None:
                continue
            if case["delta"] < args.min_delta or case["cover"] < args.min_cover:
                print(
                    f"skip {stem}: delta {case['delta']:.2f} cover {case['cover']:.2f}",
                    flush=True,
                )
                continue
            cases.append(case)
            print(f"{len(cases)} {stem} mask", flush=True)
            continue
        boxes = pick_boxes(background_mask, image, args.boxes, args.box_size)
        kept = 0
        for box in boxes:
            if len(cases) >= args.cases:
                break
            if args.per_stem and kept >= args.per_stem:
                break
            x1, y1, x2, y2 = box
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[y1:y2, x1:x2] = 255
            case = build_case(
                model, image, mask, stem, args.pad, args.margin, args.max_display,
                transfer_kw,
            )
            if case is None:
                continue
            if case["delta"] < args.min_delta or case["cover"] < args.min_cover:
                print(
                    f"skip {stem} box={list(box)}: delta {case['delta']:.2f} "
                    f"cover {case['cover']:.2f}",
                    flush=True,
                )
                continue
            cases.append(case)
            kept += 1
            print(f"{len(cases)}/{args.cases} {stem} box={list(box)}", flush=True)
        if len(cases) >= args.cases:
            break

    if not cases:
        print("no case built")
        return 1

    rng = random.Random(args.seed)
    key = {"seed": args.seed, "pad": args.pad, "transfer": transfer_kw, "cases": []}
    for index, case in enumerate(cases):
        for name in ("source", "outline"):
            cv2.imwrite(str(out_dir / "images" / f"{index:02d}_{name}.png"), case["crops"][name])

        order = ["lama", "detail"]
        rng.shuffle(order)
        detail_label = ""
        for label, name in zip(LABELS, order):
            cv2.imwrite(
                str(out_dir / "images" / f"{index:02d}_{label}.png"), case["crops"][name]
            )
            if name == "detail":
                detail_label = label
        key["cases"].append(
            {
                "stem": case["stem"],
                "detail_label": detail_label,
                "deficit": case["deficit"],
                "match": case["match"],
                "hp_lama": case["hp_lama"],
                "hp_detail": case["hp_detail"],
                "delta": case["delta"],
                "cover": case["cover"],
                "offsets": case["offsets"],
                "area_ratio": case["area_ratio"],
            }
        )

    (out_dir / "key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1) + "\n"
    )
    write_html(out_dir, cases, key)
    print(f"\n{len(cases)} cases -> {out_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
