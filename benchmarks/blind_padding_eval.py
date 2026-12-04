"""盲评 padding 的静态页面生成器（本地，不进 CI）。

对样本目录里的每组 `image + *_mask.png`：

1. 用 `decide_context` 算复杂度并分低/中/高三档，每档等距抽 `--per-tier` 张；
2. 用 Dynamic 策略 + 固定 padding（`--pads`）各推理一次，按 mask 外接框加
   `--margin` 裁出同一块画面；
3. 每张样本的 padding 顺序用 `--seed` 打乱成 A/B/C，页面只显示字母，映射写进
   `key.json`；页面上的选择存 localStorage，可导出 `answers.json`。

产物落在 `--out-dir`（默认放在样本目录旁边，避免 `/tmp` 重启丢失）：
`index.html`、`images/`、`key.json`。人工盲评结果用来判断某一档的 padding 是否
真的更好，而不是拿 `*_cleanup.png` 当质量金标准。
"""

import argparse
import html
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.dynamic_context_ab import (  # noqa: E402
    find_pairs,
    load_pair,
    tier_of,
)
from iopaint.helper import boxes_from_mask, dilate_mask  # noqa: E402
from iopaint.model import models  # noqa: E402
from iopaint.model.helper.dynamic_context import decide_context  # noqa: E402
from iopaint.schema import (  # noqa: E402
    DynamicContextConfig,
    HDStrategy,
    InpaintRequest,
)

LABELS = ("A", "B", "C", "D")


def pick_cases(scored: List[dict], per_tier: int) -> List[dict]:
    cases: List[dict] = []
    for tier in ("low", "mid", "high"):
        bucket = sorted(
            (item for item in scored if item["tier"] == tier),
            key=lambda item: item["complexity"],
        )
        if not bucket:
            continue
        if len(bucket) <= per_tier:
            picked = bucket
        else:
            step = (len(bucket) - 1) / (per_tier - 1) if per_tier > 1 else 0
            indexes = sorted({int(round(i * step)) for i in range(per_tier)})
            picked = [bucket[i] for i in indexes]
        cases.extend(picked)
    return cases


def scan_cases(
    model,
    pairs,
    pads: List[int],
    cfg: DynamicContextConfig,
    margin: int,
    max_display: int,
    max_area: float,
    min_diff: float,
) -> List[dict]:
    """先跑一遍所有样本，只保留“看得出差别”的：大面积 mask 与平坦背景上的
    重绘在 64/128/256 下几乎逐位相同，放进盲评只会浪费注意力。"""
    scored: List[dict] = []
    for index, pair in enumerate(pairs):
        image, mask, _ = load_pair(pair)
        mask = dilate_mask(mask, InpaintRequest().mask_dilate)
        area_ratio = float((mask >= 127).mean())
        if area_ratio > max_area:
            print(f"[skip area] {pair['stem']} {area_ratio:.3f}")
            continue
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        boxes = boxes_from_mask(mask)
        decisions = [decide_context(rgb, mask, box, cfg) for box in boxes]
        complexity = max((d.complexity for d in decisions), default=0.0)
        left, top, right, bottom = display_crop(image, mask, margin)
        results = [run_pad(model, image, mask, pad) for pad in pads]
        mask_pixels = mask >= 127
        diffs = []
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                diff = np.abs(
                    results[i].astype(np.int16) - results[j].astype(np.int16)
                )
                diffs.append(float(diff[mask_pixels].mean()))
        max_diff = max(diffs, default=0.0)
        print(
            f"[{index + 1}/{len(pairs)}] {pair['stem']} "
            f"area={area_ratio:.4f} complexity={complexity:.3f} diff={max_diff:.2f}"
        )
        if max_diff < min_diff:
            continue
        source_crop = image[top:bottom, left:right]
        outline = source_crop.copy()
        contours, _ = cv2.findContours(
            mask[top:bottom, left:right], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(outline, contours, -1, (0, 0, 255), 2)
        scored.append(
            {
                "pair": pair,
                "complexity": float(complexity),
                "tier": tier_of(complexity, cfg),
                "area_ratio": area_ratio,
                "diff": round(max_diff, 2),
                "source": fit_for_display(source_crop, max_display),
                "outline": fit_for_display(outline, max_display),
                "crops": {
                    pad: fit_for_display(result[top:bottom, left:right], max_display)
                    for pad, result in zip(pads, results)
                },
            }
        )
    return scored


def display_crop(image: np.ndarray, mask: np.ndarray, margin: int) -> tuple:
    boxes = boxes_from_mask(mask)
    x1 = min(int(box[0]) for box in boxes)
    y1 = min(int(box[1]) for box in boxes)
    x2 = max(int(box[2]) for box in boxes)
    y2 = max(int(box[3]) for box in boxes)
    h, w = image.shape[:2]
    left = max(0, x1 - margin)
    top = max(0, y1 - margin)
    right = min(w, x2 + margin)
    bottom = min(h, y2 + margin)
    return left, top, right, bottom


def fit_for_display(crop: np.ndarray, max_side: int) -> np.ndarray:
    h, w = crop.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    interpolation = cv2.INTER_AREA
    if scale >= 1.0:
        # 小 mask 的裁块只有两三百像素，放大到短边 420 再交给页面，点击看大图时
        # 不需要浏览器再插值；INTER_NEAREST 保留原始像素差。
        if min(h, w) >= 420:
            return crop
        scale = 420 / min(h, w)
        interpolation = cv2.INTER_NEAREST
    return cv2.resize(
        crop,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=interpolation,
    )


def run_pad(model, image: np.ndarray, mask: np.ndarray, pad: int) -> np.ndarray:
    cfg = DynamicContextConfig(force_pad=pad)
    request = InpaintRequest(hd_strategy=HDStrategy.DYNAMIC, dynamic_context=cfg)
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    return model(rgb, mask, request)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Padding 盲评</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1280px; padding: 24px; font: 15px/1.5 system-ui, sans-serif; }
h1 { font-size: 20px; margin: 0 0 8px; }
.hint { opacity: .75; margin: 0 0 20px; }
.card { border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
  border-radius: 10px; padding: 12px 14px 14px; margin: 0 0 20px; }
.card header { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.card h2 { font-size: 15px; margin: 0; }
.meta { font-size: 12px; opacity: .65; }
.context { display: flex; gap: 10px; margin: 10px 0 0; }
.context figure { margin: 0; }
.context img { height: 110px; width: auto; display: block; border-radius: 6px;
  border: 1px solid color-mix(in srgb, currentColor 12%, transparent); }
.figures { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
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
@media (max-width: 760px) {
  .figures { grid-template-columns: 1fr; }
  .context img { height: 80px; }
}
</style>
</head>
<body>
<h1>Padding 盲评</h1>
<p class="hint">每张样本的三个结果是同一块画面、不同 padding 的重绘。字母已打乱，
页面不会显示具体数值；点图可放大，凭你的判断选更像原场景、接缝更自然的一张。选完
点“提交并揭晓”再显示映射。</p>
__CARDS__
<footer>
  <button type="button" id="submit">提交并揭晓</button>
  <span id="progress">已评 0 / __TOTAL__</span>
  <button type="button" id="download" disabled>下载 answers.json</button>
</footer>
<pre id="report"></pre>
<div id="lightbox"><img alt=""></div>
<script>
const KEY = "padding-blind-eval-v2";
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
  const labels = Object.keys(KEYDATA.cases[index].pads);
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
  const rows = KEYDATA.cases.map((item, index) => {
    const choice = choices[index] || "unrated";
    counts[choice] = (counts[choice] || 0) + 1;
    let picked = "-";
    if (choice !== "same" && choice !== "unrated") picked = item.pads[choice];
    return `${String(index + 1).padStart(2, "0")}  ${item.stem}  选 ${choice}  实际 pad ${picked}`;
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

def write_html(out_dir: Path, cases: List[dict], pads: List[int], key: dict) -> None:
    cards = []
    for index, case in enumerate(cases):
        context = "".join(
            f'<figure><img src="images/{index:02d}_{name}.png" alt="{label}">'
            f"<figcaption>{label}</figcaption></figure>"
            for name, label in (("source", "原图"), ("outline", "mask 位置（红框）"))
        )
        figures = "".join(
            f'<figure><img src="images/{index:02d}_{label}.png" alt="{label}">'
            f"<figcaption>{label}</figcaption></figure>"
            for label in LABELS[: len(pads)]
        )
        flicker = (
            '<div class="flicker" data-case="%d">'
            '<button type="button" class="play">⏵ 闪烁对比</button>'
            '<label>速度 <input type="range" class="speed" min="120" max="800" '
            'step="20" value="260"></label>'
            '<span class="flicker-note"></span>'
            "</div>"
            '<div class="stage"><img alt="flicker"></div>' % index
        )
        buttons = "".join(
            f'<button type="button" data-case="{index}" data-choice="{label}">{label}</button>'
            for label in LABELS[: len(pads)]
        )
        buttons += (
            f'<button type="button" data-case="{index}" data-choice="same">一样 / 看不出</button>'
        )
        cards.append(
            f'<section class="card" data-case="{index}">'
            f'<header><h2>样本 {index + 1}</h2>'
            f'<span class="meta">复杂档 {html.escape(case["tier"])} · 复杂度 '
            f'{case["complexity"]:.3f}</span></header>'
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
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", default="lama")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pads", default="64,128,256")
    parser.add_argument("--per-tier", type=int, default=4)
    parser.add_argument("--margin", type=int, default=80)
    parser.add_argument("--max-display", type=int, default=960)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--max-area", type=float, default=0.05)
    parser.add_argument("--min-diff", type=float, default=1.0)
    parser.add_argument("--scan-limit", type=int, default=0)
    parser.add_argument("--html-only", action="store_true")
    args = parser.parse_args()

    sample_dir = args.sample_dir.expanduser()
    out_dir = args.out_dir or (sample_dir / "blind-eval")
    out_dir = out_dir.expanduser()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    pads = [int(v) for v in args.pads.split(",") if v.strip()]
    if len(pads) > len(LABELS):
        print(f"at most {len(LABELS)} pads are supported")
        return 1

    if args.html_only:
        key = json.loads((out_dir / "key.json").read_text())
        cases = [
            {"tier": item["tier"], "complexity": item["complexity"]}
            for item in key["cases"]
        ]
        write_html(out_dir, cases, key["pads"], key)
        print(f"open {out_dir / 'index.html'}")
        return 0

    cfg = DynamicContextConfig()
    pairs = find_pairs(sample_dir)
    if not pairs:
        print(f"no image/*_mask.png pairs in {sample_dir}")
        return 1
    if args.scan_limit:
        pairs = pairs[: args.scan_limit]

    model = models[args.model](args.device)
    warm_image = np.zeros((512, 512, 3), np.uint8)
    warm_mask = np.zeros((512, 512), np.uint8)
    warm_mask[200:312, 200:312] = 255
    model(
        warm_image,
        warm_mask,
        InpaintRequest(
            hd_strategy=HDStrategy.DYNAMIC,
            dynamic_context=DynamicContextConfig(force_pad=128),
        ),
    )

    scored = scan_cases(
        model,
        pairs,
        pads,
        cfg,
        args.margin,
        args.max_display,
        args.max_area,
        args.min_diff,
    )
    cases = pick_cases(scored, args.per_tier)
    if not cases:
        print("no case survives --max-area/--min-diff; lower --min-diff")
        return 1
    rng = random.Random(args.seed)
    key = {"seed": args.seed, "pads": pads, "cases": []}
    for index, case in enumerate(cases):
        cv2.imwrite(
            str(out_dir / "images" / f"{index:02d}_source.png"), case["source"]
        )
        cv2.imwrite(
            str(out_dir / "images" / f"{index:02d}_outline.png"), case["outline"]
        )

        order = list(pads)
        rng.shuffle(order)
        mapping: Dict[str, int] = {}
        for label, pad in zip(LABELS, order):
            cv2.imwrite(
                str(out_dir / "images" / f"{index:02d}_{label}.png"),
                case["crops"][pad],
            )
            mapping[label] = pad
        key["cases"].append(
            {
                "stem": case["pair"]["stem"],
                "tier": case["tier"],
                "complexity": round(case["complexity"], 4),
                "area_ratio": round(case["area_ratio"], 4),
                "pad_diff": case["diff"],
                "pads": mapping,
            }
        )
        print(f"{index + 1}/{len(cases)} {case['pair']['stem']} ({case['tier']})")

    (out_dir / "key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1) + "\n"
    )
    write_html(out_dir, cases, pads, key)
    print(f"open {out_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
