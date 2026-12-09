# Dynamic context strategy

`--hd-strategy Dynamic` (`HDStrategy.DYNAMIC`) is a third crop strategy beside
`Original` / `Resize` / `Crop`. Crop uses one fixed margin — the web UI and
`web_app/src/lib/const.ts` hard-code `Crop` with `hd_strategy_crop_margin=128`.
Dynamic keeps the per-contour crop, but decides each contour's margin from the
mask geometry. The pixels around the hole are still scored (entropy, structure,
self-similarity) and the score is logged, but the defaults no longer let it grow
the window: a 156-box ground-truth calibration found no measurable gain from
more context at 192 or 256px, only extra time. `alpha` / `high_pad` remain
tunable for content classes where that changes.

Trigger: touching `iopaint/model/helper/dynamic_context.py`,
`InpaintModel._dynamic_context_call` in `iopaint/model/base.py`, the
`DynamicContextConfig` fields in `iopaint/schema.py`, or running the A/B script.

## Pipeline

`InpaintModel.__call__` dispatches `HDStrategy.DYNAMIC` to
`_dynamic_context_call` before the CROP/RESIZE branches (both `fixed_size`
models keep their own path). For every box from `boxes_from_mask(mask)`:

1. `decide_context(image, mask, box, cfg)`:
   - `force_pad` short-circuits the whole decision (debug / A-B only).
   - `geometry_pad`: `pad = base_pad`; area ratio > `area_ratio_mid` → `pad *
     area_pad_scale`; > `area_ratio_high` → at least `area_high_pad`.
   - Complexity is skipped when the geometry pad already reaches
     `skip_complexity_at_pad` or `enable_complexity=False`.
   - Otherwise a local patch (`box` grown by `2*ring_width`, longest side capped
     at `thumb_size`) gets a ring = `distanceTransform(mask==0) <= ring_width`
     (the background pixels within `ring_width` of the mask), and four metrics:
     - `entropy`: per-`block_size` histogram entropy of ring pixels (mean, p75);
     - `coherence`: structure-tensor `(λ1-λ2)/(λ1+λ2)` averaged on the ring;
     - `grad_mag`: Sobel magnitude on the ring;
     - `match_dist`: each boundary query block's nearest same-size block inside
       the ring, normalized SSD ÷ 255², median over queries — low means the
       surroundings repeat, so the model has plenty of usable context.
   - `complexity = w_entropy*Hn + w_match*match + w_interaction*interaction`,
     each term clipped to 0..1 by `entropy_ref` / `match_dist_ref` / `grad_ref`.
     Below `complexity_low` keep `base_pad`, above `complexity_high` take
     `max(base_pad, high_pad)`, in between `base_pad * (1 + alpha*c)`. Defaults
     are `alpha=0.0` and `high_pad=base_pad`, so the score does not move the pad;
     the calibration below is why.
   - `pad = max(geometry, dynamic)`, clamped to `[min_pad, max_pad]`; the rect is
     `crop_rect(bbox, pad, mask.shape)` (centered where possible, shifted at the
     border, asymmetric allowed). Flags record `forced_pad`,
     `complexity_skipped`, `ring_empty`, `pad_capped`, `edge_clamped`,
     `downscaled`.
2. `_dynamic_region_forward`: if the window's longest side exceeds
   `max_input_side` (2048), resize to that limit, infer, then `INTER_CUBIC`
   back to the window. Whole-image inference is never used for a dynamic crop.
3. `seam_score` on the result: mean Sobel magnitude in a `seam_band` stripe just
   inside the mask boundary divided by the mean in the neighbouring ring. If
   `score > seam_ratio` **and** the band gradient is at least `seam_min_grad`
   (10.0), the crop is re-run once with `pad*1.5` (still ≤ `max_pad`) and the
   score is re-measured. The ratio alone fires on flat backgrounds where the
   ring gradient is ~0; the absolute floor is what keeps that from wasting a
   forward pass. Both the band and the ring live inside `bbox + ring_width`, so
   the gradients, the `distanceTransform` and the mask are computed on that
   sub-rectangle only. The full-window version spent 657ms on a centred 0.35MP
   mask (97×97 ellipse dilate ×2 + full-frame Sobel); the sub-rect version is
   13.6ms, and a stroke spanning the whole 17.8MP frame drops 702ms → 173ms.
   `Sobel` reads the uint8 grey plane directly (bit-identical to an explicit
   float32 cast, saves a 14.8MP copy) and the magnitude uses `cv2.magnitude`
   (37.9 → 12.5ms; `hypot` vs `sqrt(gx²+gy²)` differs only by float rounding,
   mean 7.5e-6, and the gate decision is unchanged across 40 random masks).
4. `_paste_mask_region` copies back only the mask plus `paste_feather` (3px,
   Gaussian) — outside that region every pixel equals the input, so a dynamic
   run never re-encodes untouched image content. The feather fades **outward
   only** (`alpha = max(blur(mask), mask)`): a plain blurred alpha is ~0.5 on
   the mask boundary and blends half of the original watermark back in, which
   reads as a translucent ghost. Two limits keep the cost proportional to the
   mask, not the window: mask interior (alpha == 1 by construction) goes through
   an integer `cv2.copyTo`, and the float blend runs only on `_PASTE_TILE` (128px)
   tiles that contain feather-ring pixels. The alpha itself is still computed on
   the whole window — blurring a sub-rectangle instead differs by 7e-9 in float32
   (SIMD alignment), which flips a few outermost ring pixels by 1/255. On the
   17.8MP long-stroke window the un-tiled version cost ~470ms and the tiled
   blend ~90ms (5-run medians, pixel-identical). A float32 `result` (diffusion with
   `sd_keep_unmasked_area`) takes a separate branch: `cv2.copyTo` silently
   no-ops on dtype mismatch, and blending a pre-quantised copy shifts a few
   hundred pixels by 1. Inside the mask alpha is exactly 1, so the float branch
   is `result.astype(uint8)` there and tiles the ring like the uint8 path.

Each contour logs one INFO line:

```
dynamic_context {"bbox": [...], "rect": [...], "pad": 128, "complexity": 0.216,
 "area_ratio": ..., "entropy": ..., "match_dist": ..., "interaction": ...,
 "flags": [...], "seam_score": 1.28, "seam_band_grad": ..., "seam_ring_grad": ...,
 "seam_rerun": false, "seam_failed": false}
```

`ContextDecision.to_dict()` is the full field list; the line is JSON so a
benchmark or a log reader can parse it without importing the module.

## Mask coverage

`InpaintRequest.mask_dilate` (default 2, 0 disables) grows the binary mask with
an elliptical kernel in `Api._inpaint_blocking` and `batch_processing`, before
any strategy runs. Hand-drawn masks and segmentation output usually stop at the
opaque body of a watermark/logo; the anti-aliased rim and JPEG ringing just
outside stay unmasked and survive inference as isolated dots. Two pixels also
restores thin structures the mask cut through — on a tight mask over a yellow
curb edge, the edge was notched at `dilate=0` and continuous at `dilate>=1`.
This is independent of `hd_strategy`, so Crop users get it too.

A 10px dilation is **not** a repair for the problem samples. On eight images
flagged in `~/problem-pics.md` (black smear on fur, a grid background collapsing
into mud, watermark halos), `benchmarks/problem_pics_report.py` ran both dilate
values at `alpha=0.5`/`high_pad=256`:

| sample | dilate=2 MAE in mask | dilate=10 MAE in mask |
| --- | --- | --- |
| 1796379647306 | 3.09 | 5.64 |
| 1796013632959 | 6.56 | 8.76 |
| 1796013659476 | 3.96 | 10.04 |
| 1796379771007 | 4.60 | 8.10 |
| 1796379896817 | 0.49 | 2.31 |
| 1796383169898 | 3.70 | 6.17 |
| 1796390635316 | 7.45 | 21.05 |
| 1796390788746 | 5.74 | 9.70 |

PSNR against `*_cleanup.png` drops by the same amount, and the visual panels
show why: 10px eats real fur and background texture that the mask already
covered, and on 1796013659476 the white/red fur boundary is flattened into a
smear that is worse than dilate=2. The artifacts come from LaMa's smooth prior
when the source has no usable colour information behind the mask, not from the
mask stopping a pixel short, so the default stays at 2. The dilation does move
complexity around (five of the eight cross into the 256 tier at `dilate=10`,
two stay at 146–153, one stays at 128), which is why the report prints both
rows side by side.

## Configuration

All knobs live in `DynamicContextConfig` (`iopaint/schema.py`), default-off
everywhere except when the strategy is selected. `ApiConfig.dynamic_context` is
`exclude=True`, so the config dumped at startup stays flat and older
`typer-config` wrappers keep working; `--dynamic-context path.json` loads a
partial JSON (`DynamicContextConfig(**data)`, unknown keys error out). The same
fields can travel in a `/api/v1/inpaint` request (`InpaintRequest.dynamic_context`)
or in a batch `--config` JSON. `Api._inpaint_blocking` copies the server config
onto each request, so `--dynamic-context` wins over request-level defaults.

To let complexity raise the pad up to 256px without changing the schema
defaults, pass a partial JSON with the three relevant fields:

```json
{"alpha": 0.5, "high_pad": 256, "max_pad": 256}
```

`max_pad=256` keeps the ceiling equal to `high_pad`; leaving it at 512 lets the
seam rerun (1.5×) exceed the sizing the ground-truth calibration covers. On the
eight problem samples this mapping sends five to 256 and leaves two at 146–153
and one at 128 (`mask_dilate=10` sends the same five to 256 with a different
split). It changes which window is used, not whether the missing texture can be
reconstructed — the blind passes below show no preference for the result.

The defaults come from the 39-pair set that was in `~/下载` when they were
measured: flat backgrounds scored 0.04–0.05, regular texture 0.10–0.21, complex
irregular texture 0.33–0.46, which is why `complexity_low=0.2`,
`complexity_high=0.45` and `match_dist_ref=0.002` (the comment next to each field
records the band). The 31 pairs there now land in 0.047–0.190 (low), 0.206–0.407
(mid) and 0.515–0.796 (high), so the two thresholds still fall in the gaps. Those
samples carry complete masks and acceptable existing output, so they are a smoke
and regression baseline — they are not hard negatives and do not prove that
128px is enough anywhere; see "Sample register" below before treating the
thresholds as validated. What they do pin down is that raising the pad does not
help: see "Ground-truth padding calibration".

## Ground-truth padding calibration

`*_cleanup.png` cannot judge padding because the reference itself is the old
`margin=128` Crop output. The calibration masks 64/96/128/160px boxes on clean
image regions away from the user's mask and scores the result against the
original pixels, which are a real ground truth. On the 39 pairs that were in
`~/下载` when it ran (156 boxes, pads 128/192/256):

| pad | mean PSNR | mean Δ vs 128 | median time |
| --- | --- | --- | --- |
| 128 | 18.33 dB | — | 0.232 s |
| 192 | 18.35 dB | +0.02 dB | 0.283 s |
| 256 | 18.33 dB | 0.00 dB | 0.330 s (1.42×) |

Wins and losses were balanced (28 up / 25 down for 192, 32 up / 33 down for
256 at a 0.05dB threshold) and complexity bins showed no trend: 128–256px of
extra context does not measurably change LaMa's reconstruction of real content.
Runtime is the only consistent difference, which is why the default keeps the
geometry pad and stops there.

## A/B verification

`benchmarks/dynamic_context_ab.py` is standalone (not collected by pytest, not in
CI). It pairs `image + *_mask.png (+ *_cleanup.png)` in a directory, prints each
contour decision, runs Dynamic plus fixed `--pads`, and writes JSON/markdown:

```bash
conda run -n iopaint python benchmarks/dynamic_context_ab.py \
  --sample-dir ~/下载 --device cuda \
  --json /tmp/opencode/ab.json --markdown /tmp/opencode/ab.md
```

`*_cleanup.png` in the sample set is the previous Crop `margin=128` output (its
pixels outside the mask are identical to the source), so PSNR against it only
measures similarity to that reference — a larger pad legitimately scores lower.
Read mask MAE, `seam_score`, and wall time together; do not treat the cleanup as
ground truth.

Measured on the original ten sample pairs (P104-100, LaMa, 3 rounds, outside-mask
MAE 0.0 for every row; that set has since been replaced and the numbers are kept
as the record of the first pass):

- At the current default every contour uses the geometry pad (128 for all ten)
  and matches `pad128` bit-for-bit. With the pre-calibration `alpha=0.5` the
  same set picked 128/142/154/256 for complexity 0.04–0.46.
- `pad64` is consistently worse inside the mask (MAE 0.66 vs 0.51, 1.62 vs 0.85,
  1.17 vs 1.0) — that is the case the geometry rule is meant to avoid.
- Seam reruns drop to zero at the default floor; only one `pad64` contour of the
  5790×3860 image fires (ratio 1.57) and its rerun reports `seam_failed=false`.
- Time tracks window area: dynamic 0.12–0.78 s, pad64 0.07–0.57 s, pad128
  0.09–0.63 s, pad256 0.22–1.31 s. The low end of the dynamic range is the same
  cost as Crop; the high end is the price of a bigger window on a complex mask.
  TorchScript's profiling executor is slow for the first two forwards of a graph
  (up to 1.8 s here), so the script discards them (`time_first` keeps the number).

### Blind human check

`benchmarks/blind_padding_eval.py` answers "does the bigger window look better"
without revealing which pad is which. It scans every pair, drops masks above
`--max-area` (default 0.05 of the image) and cases whose 64/128/256 results
differ by less than `--min-diff` mean abs inside the mask (default 1.0; below
that the three crops are visually identical and the case carries no signal),
then picks `--per-tier` cases per complexity tier. Each case shows the source,
a red mask outline, and A/B/C with the pad order shuffled per `--seed`; choices
live in localStorage and "submit" reveals the mapping and downloads
`answers.json`.

```bash
conda run -n iopaint python benchmarks/blind_padding_eval.py \
  --sample-dir <sample-dir> --per-tier 4
# open <sample-dir>/blind-eval/index.html
```

Output defaults to `<sample-dir>/blind-eval` rather than `/tmp`, so the images
survive a reboot. Read the answers against the tiers: a low tier that mostly
says "same" and a high tier that prefers the larger pad supports the current
decision; a low tier that systematically prefers 256 contradicts the
ground-truth calibration and warrants re-checking the crop coordinates or the
sample selection.

Each card also has a `⏵ 闪烁对比` button: it hides the A/B/C grid and cycles one
full-size stage through the three crops (slider 120–800 ms, default 260),
labelling the crop currently on screen. Flicking is how a difference that
survives the side-by-side layout can become noticeable at all. Only one card
flickers at a time; starting another stops the first.

Three blind passes, same page generator and shuffled A/B/C labels:

- 12 cases (4 per tier): 7 ties; the five non-ties split 128 ×2, 64 ×2, 256 ×1.
  The high tier picked 128, 64, 64 and one tie.
- 20 cases (8 low, 8 mid, 4 high): 4 ties; picks split 64 ×5, 128 ×5, 256 ×6.
  Per tier: low 256 ×4 / 128 ×2 / 2 ties, mid 128 ×3 / 64 ×2 / 256 ×1 / 2 ties,
  high 64 ×3 / 256 ×1.
- 19 cases (5 low, 8 mid, 6 high) drawn from the 31 masked pairs in `~/下载`
  after the sample set was replaced; the page added the flicker button. 6 ties;
  picks split 64 ×5, 128 ×5, 256 ×3. Per tier: low 64 ×1 / 128 ×1 / 3 ties, mid
  64 ×3 / 128 ×2 / 256 ×2 / 1 tie, high 64 ×1 / 128 ×2 / 256 ×1 / 2 ties.

Across the passes, 34 non-ties are 64 ×12, 128 ×12, 256 ×10. Ten samples
appeared in two passes early on and seven kept the same judgement after the
labels were reshuffled. No pass shows a direction, including the high tier that
the original expectation said should prefer 256 — in the third pass the two
cases with the largest inside-mask spread (6.63 and 7.58 mean abs) picked 256
once and tie once. The default therefore stays geometry-only and the blind
preference is recorded as evidence against raising padding rather than as a
search for a numeric best. Display size matters more than the crop: the second
round's larger images cut ties from 7/12 to 4/20 without creating a preference,
and the flicker button in the third round did not reduce ties further (6/19).

A second ground-truth pass over the same 156-box scheme adds pad 384: mean PSNR
128/256/384 = 30.04/30.07/29.99 dB, per-box wins (0.05 dB deadband) 57/38/33
with 28 ties. 384 recovers nothing 256 missed. On the 39 sample pairs that pass
covered, the geometry term never leaves `base_pad` — the largest mask is 1.23% of
the image, far below `area_ratio_mid=0.05` — so every decision lands on pad 128
and `max_pad=512` is never reached. The replaced 31-pair set behaves the same
(largest mask 1.40%, all 31 decisions at 128). With the default
`alpha=0`/`high_pad=128` the mapping's reachable range is 128–256 (geometry) or
128 (`force_pad` aside), so the ceiling is a guard, not a regime this sample set
exercises.

## Problem sample report

`benchmarks/problem_pics_report.py` reads one stem per line from
`~/problem-pics.md` (text after `#` is the user's symptom note), re-runs each
case at two `mask_dilate` values with a configurable `alpha`/`high_pad`, and
writes a persistent HTML report plus one panel per case:

```bash
conda run -n iopaint python benchmarks/problem_pics_report.py \
  --out-dir ~/下载/problem-report --margin 60 --max-display 820
```

Each panel is `source (red = mask) | before (cleanup) | after dilate=2 | after
dilate=10` cropped around the mask, and the table prints area ratio,
complexity/tier/pad for both dilations, and the seam score. `report.json` carries
the same numbers including `psnr_vs_cleanup`, `mae_vs_cleanup_in_mask`,
`outside_mae` (0.0 for every case — the strategy never touches pixels outside
the mask), and per-contour seam records.

## Detail transfer (measured, not wired)

A bigger window does not restore what LaMa cannot see. `benchmarks/detail_transfer.py`
tests the follow-up idea directly: keep LaMa's colour and borrow only the
high-frequency residual. Each hole block is matched to a ring block by its
low-frequency signature on a 4× thumbnail (so a borrowed patch has roughly the
right colour), then that donor's high-pass residual (`patch - GaussianBlur`) is
accumulated through a Hanning window, `gain`-scaled, capped at `max_amp`, and
added to the LaMa result. Nothing under `iopaint/` imports it.

Self-supervised boxes (real content hidden, original pixels as GT, pad 96,
`gain=2 block=16 sigma=1.2 max_amp=120 donor_margin=24`, 18 boxes over six
samples): high-pass std 9.69 (LaMa) → 11.48 against 12.24 GT, gradient energy
64.59 → 72.35 against 83.25 GT, PSNR −0.20 dB. The PSNR loss is the expected
cost — PSNR rewards the smoothed answer — and it also means the metric cannot
choose the parameters: per box PSNR is always down (−0.05 to −0.65 dB) while
high-pass energy rises from 0.79× to 0.94× GT.

The `gain`/`block` sweep (`hp_ratio` vs GT / ΔPSNR) shows where it overshoots:
1.0/16 → 0.82/−0.11, 1.5/16 → 0.92/−0.20, 2.5/16 → 1.14/−0.42, 2.5/24 →
1.16/−0.54, 4.0/24 → 1.52/−1.01, 2.5/32 → 1.15/−0.62. Past roughly 1.15× GT the
borrowed structure reads as artefacts. `donor_margin` walks the donor block away
from the mask (erode the known area, require the whole donor block inside it):
margin 24 at `gain=3` matches margin 0 at `gain=2` (1.07 vs 1.03, −0.31 vs
−0.30 dB), so it changes which pixels are borrowed more than it changes cost.

Visual check on the problem samples (mask dilated 5×5, crops around the
watermark zoomed with nearest-neighbour): the wire mesh of 1796013632959
recovers its lines at `gain` 1.0–2.0 and does not redraw the watermark glyphs;
dense fur (1796013659476, 1796390635316) gains visible strands but picks up a
few donor-coloured specks at `gain ≥ 2` that `donor_margin=24` only partly
removes; grass over a defocused background (1796379771007) turns into vertical
streaks; fur LaMa already renders well (1796390788746) just becomes
over-sharpened. The requirement is "the ring holds real structure to borrow",
and `ring_coherence` — the structure-tensor coherence of the ring, 0.66–0.76 on
the three cases that benefit and 0.51–0.55 on the two that do not — does not
predict it on the self-supervised boxes (`corr(coherence, ΔPSNR) = −0.04`; gating
at 0.60 keeps 9/15 boxes and makes the mean ΔPSNR worse, −0.26 vs −0.23 dB).
Without a switch that survives that test, the transform stays out of the
inference path: enabling it on every hole would sharpen the samples where the
hole is genuinely flat background.

Cost is the other blocker, and it is in the matching, not the transfer:
`match_offsets` builds one `holes × ring` distance matrix and the proximity
penalty broadcasts two float32 temporaries over it — 2224 × 452128 took 10.9 s
of a 16.0 s match on 1796390788746 (141512-pixel hole). The penalty saturates at
`PENALTY_RADIUS` (30 thumbnail pixels), so past that radius every donor carries
the same constant and ranking among them is pure feature distance. Matching
runs in two passes instead: a feature-only argmin over `coarse` (default 8192)
evenly thinned ring points, then an exact feature + proximity distance over the
ring points within the saturation radius of each hole, with holes sharing a grid
cell solved as one matrix. On the same sample that is 18.35 s → 0.43 s (42×) with
1982/2224 donors identical and 0.07% of pixels differing; 1796379771007 goes
7.60 s → 0.42 s (18×), small masks are unaffected (0.12 s → 0.05 s).

The transfer itself is 0.04–0.68 s depending on block count.

High-pass energy cannot grade that trade: shuffled donors (same hole positions,
random ring coordinates) reach 10.93 against the dense optimum's 9.21 on
1796390788746 and 10.14 against 7.62 on 1796013659476 — borrowing arbitrary
texture raises the statistic more than borrowing matching texture. Agreement
with the dense choice, not `hp`, is what the two-pass matcher is checked against.

The blind comparison says the transfer loses, and says which knob does it.
`benchmarks/detail_ab_eval.py` renders LaMa against LaMa plus the residual for
the same hole, shuffles A/B and records `deficit` (hole gradient over ring
gradient), `match` (hole-to-ring feature distance over the ring's own spread) and
`cover` (share of hole pixels that receive any donor) next to the answer. Two
rounds, `gain=2`: 3/24 over hidden 160×160 clean boxes and 2/12 over the samples'
own `<stem>_mask.png`, 5/36 combined at `p = 1.3e-5`. No recorded statistic gates
that: the two preferred cases carry `match` 0.039 and 0.006 while rejected ones
carry 0.010, and `deficit` overlaps across the whole range.

What does predict rejection is the amount of grain it adds. `hp_ratio`, the
hole's high-pass std after the transfer over before it, is 1.18–1.71 at `gain=2`
(mean 1.39) on real masks — above the ring's own texture level — and the seven
cases past 1.4 were rejected unanimously while both preferences sat at 1.27 and
1.30 (`corr(hp_ratio, preferred) = −0.35`, n=12). Sweeping `gain` on the same 14
samples gives 1.04 / 1.13 / 1.25 / 1.39 mean `hp_ratio` at 0.5 / 1.0 / 1.5 / 2.0.
The 18-box calibration picked 2.0 to reach 0.94× GT, and GT was the original
unbroken content — on a real hole the surroundings are often smoother than that,
so the same gain overshoots. A smaller gain removes the complaint but also most
of the visible effect.

`donor_margin` does not survive a thin mask. Its 24 pixels came from isolated
boxes, where every donor has clean room; a mask that hugs lettering or a border
has none, and the share of hole pixels receiving a donor collapses to 0–16%
(1796013632959 26% → 15% → 0%, 1796383169898 13% → 2% → 0%). With margin 24 on
real masks three of fourteen cases produced byte-identical A/B pairs. Anything
that ships this must default the margin to 0 and treat `cover` as the gate on
whether a case can show a difference at all.

## Semi-transparent watermarks (measured, not wired)

Half-transparent white lettering is the complaint that the watermark itself is
still visible, and that the texture under it is gone. Both parts are real but
they have different causes, and only the second one is fixable at the pixel
level.

A masked pixel is not lost information. If the overlay is `s = (1-w)·gt + w·255`,
the inverse `(s − 255w)/(1 − w)` restores it exactly. Measured on synthetic
overlays (known glyph, known alpha, textured 512² windows of the real samples):
true `w` gives **48.6 dB** against 16.3 dB for simply inpainting the whole blob.
The whole gap is the alpha estimate — with a uniformly wrong `w` the same
inverse gives 39.1 dB at ±0.01, 34.7 dB at ±0.02 and 27.7 dB at ±0.05. So the
question is not whether texture survives, it is whether `w` can be estimated to
a couple of hundredths without knowing the glyph.

Everything tried for that fell short:

- **Narrowing the mask first.** The gain is real when the mask is tight: a
  synthetic fat blob scores 16.98 dB and the glyph-shaped mask 24.81 dB with the
  same model (+7.8 dB), because the blob repaints clean pixels. But a detector
  built on brightening (`gray − medianBlur(gray, 61)`) cannot cut the blob
  without leaving white residue: every operating point that keeps recall ≥ 0.99
  keeps 98–100% of the blob, i.e. it degenerates into the blob, and the points
  that do cut (to 35%) drop recall to 0.55 and score 14.3 dB — below the blob at
  20.8 dB. One missed stroke pixel is a visible white ghost, so recall cannot be
  traded for precision. The `medianBlur − gray` sign is the trap here: on white
  lettering the residual is negative, and the polarity matters (interiors read
  −24 to −37, clean texture +9 to +12).
- **Selective fill.** Keep the whole blob in the network, then take LaMa only
  where the pixel looks brightened. 16.28 → 19.46 dB on synthetic, but the glyph
  outline stays half-visible: the brightened pixels get an invented texture that
  does not match the surroundings.
- **Per-pixel unmix from a LaMa guess.** `w = (s − lama)/(255 − lama)`; 18.95 dB
  unsmoothed, and iterating (unblend → inpaint → re-estimate) oscillates
  (22.01 → 18.94 → 22.63 dB) because the guess already carries the watermark.
- **Scalar alpha plus mark colour.** Collapsing per-pixel `w` to one alpha times
  a thresholded glyph helps only marginally (19.58 dB) since the estimate is
  biased low by 0.05–0.06, which is the 27.7 dB error tier. Estimating alpha by
  matching the stroke interior to the clean ring is the one cue that works with
  a true glyph (39.1 dB on synthetic), but on real samples it does not transfer:
  stroke interiors are busier than the ring (std 48.7 vs 45.6), so 2 of 5
  samples clamp alpha at its floor and solve for mark colours above 1000.

Real samples confirm the dead end (hole high-pass std, ring 10.33 for scale):
marked 26.47, plain LaMa 7.97, selective fill 14.57, per-pixel unmix 15.50,
smoothed unmix 29.26. Fill and unmix move the statistic toward the ring but the
side-by-side crops show why it does not matter: they redraw the lettering
(1796390635316 gets its yellow logo back, 1796013659476 keeps a "FuR." ghost),
while LaMa erases it. Nothing here beats inpainting the whole mask, so none of it
is wired into `iopaint/`: the residue is a limitation of the overlay, not of the
context window, and a bigger pad does not change any of these numbers.

## Sample register

The original ten pairs were replaced; the old `~/下载/sample` directory is gone
and `~/下载` now holds 31 masked pairs (plus a few unmasked photos and the
user's own `*_cleanup.png`). Scored with `decide_context` at the default config
on the `mask_dilate=2` mask, they span 0.047–0.796 and split 7 low / 18 mid /
6 high, i.e. the default thresholds see all three tiers on real input even
though every one of them still lands on pad 128 (the largest mask is 1.23% of
the image, far under `area_ratio_mid=0.05`).

Purpose: **smoke + regression** — rerun after changing the window logic and
confirm the same tier and a non-regressing mask MAE. They are not used to prove
a padding tier is correct; hard negatives (complex irregular texture,
soft-edged watermarks, text/face/hair, oversized masks) still need to be
collected and labelled by hand. Three of them (1796013632959, 1796390635316,
1796390788746) are in `~/problem-pics.md` and fail for a reason padding cannot
fix: LaMa smears the fur or the surface behind a semi-transparent sticker.

| sample | size | complexity | tier |
| --- | --- | --- | --- |
| 1796379640052 | 1620×1080 | 0.047 | low |
| IMG_1796186081938 | 4000×2668 | 0.124 | low |
| 1796013611316 | 1080×1440 | 0.144 | low |
| 1796380075617 | 6000×3376 | 0.147 | low |
| IMG_1796186079485 | 4000×3000 | 0.152 | low |
| 1796359679410 | 4672×7008 | 0.185 | low |
| 1796379896817 | 1621×1080 | 0.190 | low |
| 1796390637465 | 1620×1080 | 0.206 | mid |
| 1796013650875 | 1495×1080 | 0.213 | mid |
| IMG_1796186042237 | 6000×3376 | 0.213 | mid |
| 1796013619077 | 1080×1765 | 0.215 | mid |
| IMG_1796358951940 | 8377×5585 | 0.222 | mid |
| 1796379673015 | 3732×5999 | 0.245 | mid |
| 1796380394793 | 5247×7871 | 0.245 | mid |
| IMG_1796359239859 | 4000×6000 | 0.315 | mid |
| 1796359453739 | 4672×7008 | 0.326 | mid |
| 1796379771007 | 7008×4672 | 0.347 | mid |
| IMG_1796358944972 | 1500×2250 | 0.352 | mid |
| 1796359464370 | 4240×2832 | 0.353 | mid |
| IMG_1796297486303 | 4000×5328 | 0.386 | mid |
| 1796013609488 | 1080×1440 | 0.392 | mid |
| 1796383169898 | 8256×5504 | 0.392 | mid |
| 1796379647306 | 1080×1620 | 0.393 | mid |
| 1796013659476 | 1080×1620 | 0.395 | mid |
| IMG_1796379527068 | 4962×7443 | 0.407 | mid |
| 1796359476989 | 1080×1620 | 0.515 | high |
| 1796013613467 | 1080×1441 | 0.516 | high |
| 1796013632959 | 1439×1080 | 0.558 | high |
| 1796390788746 | 4672×6224 | 0.561 | high |
| 1796390635316 | 1080×1620 | 0.723 | high |
| 1796359441585 | 4672×7008 | 0.796 | high |

## Pitfalls

- Model contract is RGB in / BGR out (`InpaintModel.__call__`); a harness that
  feeds cv2 BGR blobs sees PSNR collapse and non-zero outside-mask MAE.
- The pasted region is mask ± `paste_feather`, so assertions on synthesized
  output must check interior pixels, not every pixel of the rectangle.
- `seam_score` divides by the ring gradient; keep `seam_min_grad` unless a new
  set of samples shows real seams in flat areas.
- `max_input_side` trades detail for speed; the resize-back uses `INTER_CUBIC`,
  so a maxed-out window is not bit-identical to the un-downscaled run.
- `@torch.inference_mode()` was tried in place of `@torch.no_grad()` on
  `InpaintModel.__call__` / `DiffusionInpaintModel.__call__`: on all ten samples
  the output bytes were identical, but the median time only moved inside noise
  (the 5790×3860 sample went 0.672 → 0.584 s, the rest ±5%), so the decorators
  stay `no_grad` — inference mode would change every model's forward path,
  including diffusion pipelines that are not covered by the fast suite, for no
  consistent gain.
