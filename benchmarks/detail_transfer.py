"""Borrow fine texture into an inpainted region instead of asking LaMa to invent it.

LaMa reconstructs the low-frequency colour of a hole but not fine structure (hair
strands, grass blades, mesh), so a patched area reads as a smooth blob even when
padding and mask coverage are right. This module keeps LaMa's colour and adds
back the *high-frequency residual* of the ring around the hole: every hole block
is matched to a ring block by its low-frequency signature (so the borrowed
strands keep the right colour) and only that block's detail band is transferred
(so the material is plausible without copying a recognisable shape).

Benchmark only — nothing under `iopaint/` imports this. Deterministic, no new
dependencies.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

FEATURE = 3  # side of the low-frequency signature patch, in thumbnail pixels
BLOCK = 16  # side of the full-resolution block whose residual is transferred
# Distance at which the proximity term stops growing; past it every far donor
# carries the same penalty, which is what lets the global pass rank them on
# feature distance alone.
PENALTY_RADIUS = 30.0


def thumbnail(image: np.ndarray, scale: int) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.resize(
        image,
        (max(1, width // scale), max(1, height // scale)),
        interpolation=cv2.INTER_AREA,
    )


def gather(image: np.ndarray, ys: np.ndarray, xs: np.ndarray, size: int) -> np.ndarray:
    """Patches of `size`x`size` centred on (y, x); returns (n, size*size*C)."""
    pad = size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))
    patches = windows[ys, xs]  # (n, C, size, size)
    return np.ascontiguousarray(patches.transpose(0, 2, 3, 1)).reshape(len(ys), -1)


def ring_and_hole(
    mask_small: np.ndarray, ring_width: int, stride: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Candidate coordinates for the hole and for the ring around it."""
    known = mask_small < 127
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1))
    ring = (cv2.dilate(known.astype(np.uint8), kernel) > 0) & known

    hole_ys, hole_xs = np.nonzero(mask_small >= 127)
    ring_ys, ring_xs = np.nonzero(ring)
    keep_h = (hole_ys % stride == 0) & (hole_xs % stride == 0)
    keep_r = (ring_ys % stride == 0) & (ring_xs % stride == 0)
    return hole_ys[keep_h], hole_xs[keep_h], ring_ys[keep_r], ring_xs[keep_r]


def match_offsets(
    base: np.ndarray,
    mask: np.ndarray,
    *,
    scale: int = 4,
    feature: int = FEATURE,
    ring_width: int = 24,
    stride: int = 2,
    proximity_penalty: float = 8.0,
    coarse: int = 8192,
) -> List[Tuple[int, int, int, int]]:
    """Match every hole block to a ring block at the same thumbnail scale.

    `base` is the inpainted image (only its low frequencies are used); returns
    (hole_y, hole_x, src_y, src_x) in thumbnail coordinates.

    A single `holes x ring` distance matrix costs 16 s on a 141k-pixel hole
    against a 452k-pixel ring, almost all of it in the proximity term. That term
    saturates at `PENALTY_RADIUS`, so far donors all carry the same constant and
    ranking among them is pure feature distance. Matching therefore runs in two
    passes: a feature-only argmin over `coarse` evenly thinned ring points, then
    an exact distance (feature + proximity) over the ring points within the
    saturation radius of each hole. Holes sharing a grid cell share that
    candidate set and are solved as one matrix.
    """
    small = thumbnail(base, scale).astype(np.float32)
    mask_small = thumbnail(mask, scale)
    hole_y, hole_x, ring_y, ring_x = ring_and_hole(mask_small, ring_width, stride)
    holes = len(hole_y)
    if not holes or not len(ring_y):
        return []

    ring_feat = gather(small, ring_y, ring_x, feature)
    hole_feat = gather(small, hole_y, hole_x, feature)
    # matching compares structure, not exposure
    ring_feat -= ring_feat.mean(axis=1, keepdims=True)
    hole_feat -= hole_feat.mean(axis=1, keepdims=True)

    # pass 1: feature distance against a uniform sample of the ring
    keep = np.arange(len(ring_y))
    if coarse and len(ring_y) > coarse:
        keep = np.linspace(0, len(ring_y) - 1, coarse).astype(np.int64)
    sample_feat = ring_feat[keep]
    sample_sq = (sample_feat**2).sum(axis=1)[None, :]
    hole_sq = (hole_feat**2).sum(axis=1)[:, None]
    rows = np.arange(holes)
    best = np.zeros(holes, np.int64)
    best_dist = np.full(holes, np.inf, np.float32)
    for start in range(0, len(keep), 4096):
        block = sample_feat[start : start + 4096]
        d = hole_sq + sample_sq[:, start : start + 4096] - 2.0 * hole_feat @ block.T
        pick = d.argmin(axis=1)
        val = d[rows, pick]
        take = val < best_dist
        best_dist = np.where(take, val, best_dist)
        best = np.where(take, keep[pick + start], best)

    # pass 2: exact distance inside the radius where the penalty still varies
    far_total = best_dist + penalty_of(
        hole_y, hole_x, ring_y[best], ring_x[best], proximity_penalty
    )
    chosen = best.copy()
    radius = int(PENALTY_RADIUS)
    cells: Dict[Tuple[int, int], List[int]] = {}
    for i in range(len(ring_y)):
        cells.setdefault((int(ring_y[i]) // radius, int(ring_x[i]) // radius), []).append(i)
    groups: Dict[Tuple[int, int], List[int]] = {}
    for n in range(holes):
        groups.setdefault((int(hole_y[n]) // radius, int(hole_x[n]) // radius), []).append(n)

    for (cy, cx), members in groups.items():
        near: List[int] = []
        for gy in (cy - 1, cy, cy + 1):
            for gx in (cx - 1, cx, cx + 1):
                near.extend(cells.get((gy, gx), ()))
        if not near:
            continue
        near = np.asarray(near, np.int64)
        rows = np.asarray(members, np.int64)
        cand = ring_feat[near]
        d = (
            (hole_feat[rows] ** 2).sum(axis=1)[:, None]
            + (cand**2).sum(axis=1)[None, :]
            - 2.0 * hole_feat[rows] @ cand.T
        )
        d += penalty_of(
            hole_y[rows][:, None],
            hole_x[rows][:, None],
            ring_y[near][None, :],
            ring_x[near][None, :],
            proximity_penalty,
        )
        pick = d.argmin(axis=1)
        local = np.arange(len(rows))
        wins = d[local, pick] < far_total[rows]
        chosen[rows[wins]] = near[pick[wins]]

    return [
        (int(hy), int(hx), int(ring_y[b]), int(ring_x[b]))
        for hy, hx, b in zip(hole_y, hole_x, chosen)
    ]


def penalty_of(hole_y, hole_x, ring_y, ring_x, proximity_penalty: float) -> np.ndarray:
    """Donor distance cost, saturated at `PENALTY_RADIUS`.

    A donor a couple of pixels across the boundary is the same object
    continuing; copying it smears the edge instead of adding texture.
    """
    dy = (hole_y - ring_y).astype(np.float32)
    dx = (hole_x - ring_x).astype(np.float32)
    penalty = dy * dy
    penalty += dx * dx
    np.minimum(penalty, PENALTY_RADIUS * PENALTY_RADIUS, out=penalty)
    penalty *= proximity_penalty
    return penalty


def transfer(
    base: np.ndarray,
    mask: np.ndarray,
    offsets: List[Tuple[int, int, int, int]],
    *,
    scale: int = 4,
    block: int = BLOCK,
    sigma: float = 1.2,
    gain: float = 1.0,
    max_amp: float = 40.0,
    donor_margin: int = 0,
) -> np.ndarray:
    """Add matched ring residuals to `base`; returns a new BGR image.

    `donor_margin` keeps donors at least that many pixels off the hole. A donor
    touching the boundary is the same object continuing, and when the mask stops
    just short of a watermark the rim still carries its anti-aliased edge —
    amplifying that ring draws ghost strokes of the removed object back in.
    """
    out = base.astype(np.float32)
    detail = np.zeros_like(out)
    weight = np.zeros(base.shape[:2], dtype=np.float32)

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
        patch = base[my0 : my0 + block, mx0 : mx0 + block].astype(np.float32)
        residual = (patch - cv2.GaussianBlur(patch, (0, 0), sigma)) * gain
        detail[y0 : y0 + block, x0 : x0 + block] += residual * window[:, :, None]
        weight[y0 : y0 + block, x0 : x0 + block] += window

    filled = weight > 1e-3
    detail[filled] /= weight[filled][:, None]
    np.clip(detail, -max_amp, max_amp, out=detail)
    out[filled] += detail[filled]
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def gradient_energy(image: np.ndarray, region: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return float(mag[region].mean())


def highpass_std(image: np.ndarray, region: np.ndarray) -> float:
    """Fine-detail energy: std of the image minus its local mean."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    return float(detail[region].std())


def ring_coherence(image: np.ndarray, mask: np.ndarray, *, ring_width: int = 48, window: int = 7) -> float:
    """How strongly the surroundings follow one direction (mesh, fur) or none (blur).

    Structure-tensor coherence of the ring around the hole. Detail transfer only
    pays off where the hole's neighbourhood has a single dominant orientation to
    copy; over a defocused background it invents streaks instead. Measured on the
    problem samples: 0.66-0.76 where the transfer helped, 0.51-0.55 where it
    made things worse.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    known = mask < 127
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1))
    ring = (cv2.dilate(known.astype(np.uint8), kernel) > 0) & known
    if not ring.any():
        return 0.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (window, window), 0)
    jyy = cv2.GaussianBlur(gy * gy, (window, window), 0)
    jxy = cv2.GaussianBlur(gx * gy, (window, window), 0)
    spread = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    major = 0.5 * (jxx + jyy) + 0.5 * spread
    minor = 0.5 * (jxx + jyy) - 0.5 * spread
    return float(((major - minor) / (major + minor + 1e-6))[ring].mean())


def psnr(reference: np.ndarray, result: np.ndarray) -> float:
    mse = ((reference.astype(np.float32) - result.astype(np.float32)) ** 2).mean()
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


def inpaint(model, image: np.ndarray, mask: np.ndarray, pad: int) -> np.ndarray:
    from iopaint.schema import DynamicContextConfig, HDStrategy, InpaintRequest

    rgb = np.ascontiguousarray(image[:, :, ::-1])
    request = InpaintRequest(
        hd_strategy=HDStrategy.DYNAMIC,
        dynamic_context=DynamicContextConfig(force_pad=pad),
    )
    return model(rgb, mask, request)


def _round(value: float, digits: int) -> float:
    """round() keeps a numpy scalar's dtype, which json refuses."""
    return float(round(float(value), digits))


def evaluate_box(
    model,
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    pad: int,
    transfer_kw: Optional[Dict[str, float]] = None,
    min_coherence: float = 0.0,
) -> Dict[str, object]:
    """Hide a real box, inpaint it, and score LaMa alone against LaMa + detail.

    `min_coherence` skips the transfer when the ring is not directional enough;
    the detailed result is then LaMa's own output and dPSNR is 0 by construction.
    """
    x1, y1, x2, y2 = box
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[y1:y2, x1:x2] = 255

    lama = inpaint(model, image, mask, pad)
    coherence = ring_coherence(image, mask)
    applied = coherence >= min_coherence
    if applied:
        offsets = match_offsets(lama, mask)
        detailed = transfer(lama, mask, offsets, **(transfer_kw or {}))
    else:
        offsets = []
        detailed = lama

    hole = mask >= 127
    return {
        "box": list(box),
        "psnr_lama": _round(psnr(image[hole], lama[hole]), 3),
        "psnr_detail": _round(psnr(image[hole], detailed[hole]), 3),
        "energy_gt": _round(gradient_energy(image, hole), 2),
        "energy_lama": _round(gradient_energy(lama, hole), 2),
        "energy_detail": _round(gradient_energy(detailed, hole), 2),
        "hp_gt": _round(highpass_std(image, hole), 2),
        "hp_lama": _round(highpass_std(lama, hole), 2),
        "hp_detail": _round(highpass_std(detailed, hole), 2),
        "ring_coherence": _round(coherence, 3),
        "applied": applied,
        "offsets": len(offsets),
    }


def pick_boxes(
    mask: np.ndarray, image: np.ndarray, count: int, size: int
) -> List[Tuple[int, int, int, int]]:
    """Deterministic clean boxes, the most textured first."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 8)
    height, width = mask.shape[:2]
    step = max(size, min(height, width) // 12)

    candidates: List[Tuple[float, int, int]] = []
    for y in range(0, height - size, step):
        for x in range(0, width - size, step):
            if mask[y : y + size, x : x + size].max() > 0:
                continue
            near = mask[max(0, y - size) : y + 2 * size, max(0, x - size) : x + 2 * size]
            if near.max() > 0:
                continue
            candidates.append((float(energy[y : y + size, x : x + size].mean()), x, y))
    candidates.sort(reverse=True)
    return [(x, y, x + size, y + size) for _, x, y in candidates[:count]]


def load_sample(sample_dir: Path, stem: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    image = None
    for ext in ("", ".png", ".jpeg", ".jpg"):
        candidate = sample_dir / (stem + ext)
        if candidate.is_file():
            image = cv2.imread(str(candidate))
            if image is not None:
                break
    if image is None:
        return None
    mask_path = sample_dir / f"{stem}_mask.png"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
    if mask is None:
        mask = np.zeros(image.shape[:2], np.uint8)
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(
            mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return image, (mask >= 127).astype(np.uint8) * 255


DEFAULT_STEMS = [
    "1796013659476",  # fur turned into a dark blob
    "1796390635316",  # fur deformed
    "1796390788746",  # same frame, bottom right
    "1796379771007",  # grass erased
    "1796013632959",  # mesh background collapsed
    "1796383169898",  # watermarked table surface
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path.home() / "下载")
    parser.add_argument("--stems", nargs="*", default=DEFAULT_STEMS)
    parser.add_argument("--model", default="lama")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pad", type=int, default=96)
    parser.add_argument("--boxes", type=int, default=3)
    parser.add_argument("--box-size", type=int, default=128)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--donor-margin", type=int, default=0)
    parser.add_argument(
        "--coarse",
        type=int,
        default=8192,
        help="ring points in the feature-only pass; 0 samples the whole ring",
    )
    parser.add_argument(
        "--min-coherence",
        type=float,
        default=0.0,
        help="skip the transfer when the ring's structure-tensor coherence is lower",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    from iopaint.model import models

    model = models[args.model](args.device)
    rows = []
    for stem in args.stems:
        loaded = load_sample(args.sample_dir, stem)
        if loaded is None:
            print(f"skip {stem}: no image")
            continue
        image, mask = loaded
        # keep the sampled boxes away from the real watermark, not just off it
        dilated = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        for box in pick_boxes(dilated, image, args.boxes, args.box_size):
            start = time.perf_counter()
            row = evaluate_box(
                model,
                image,
                box,
                args.pad,
                {"gain": args.gain, "donor_margin": args.donor_margin},
                args.min_coherence,
            )
            row["stem"] = stem
            row["seconds"] = round(time.perf_counter() - start, 2)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    if rows:
        def mean(key: str) -> float:
            return float(np.mean([row[key] for row in rows]))

        print(
            f"\n{len(rows)} boxes | dPSNR {mean('psnr_detail') - mean('psnr_lama'):+.3f} dB"
            f" | high-pass std gt {mean('hp_gt'):.2f} lama {mean('hp_lama'):.2f}"
            f" detail {mean('hp_detail'):.2f}"
            f" | gradient gt {mean('energy_gt'):.2f} lama {mean('energy_lama'):.2f}"
            f" detail {mean('energy_detail'):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
