# Ref2VA baseline vs native score-bias selection results — 2026-12-13

This is the result record for the operator-authorized cross-video selection
test. The full local artifacts, labeled videos, event contact sheets, histories,
and hashes are under:

`/Users/yuvraj/Desktop/minimax_h3/runs/ref2va_score_bias_selection_20261213/`

## Contract

Each completed pair used exactly two target arms, in this order:

1. accepted native Ref2VA baseline;
2. fixed native time-local audio-key score bias.

No neutral arm was run. The fixed score bias was:

```text
score += 2.0 * exp(-0.5 * (abs(t_key - t_query) / 8.0)^2)
```

It was limited to editable target-video queries and `cond_audio` plus the first
160 target-audio time positions. The target-audio tail was excluded. Q/K
RMSNorm, H3 RoPE, native masks, dense attention, coupling settings, sampler,
checkpoint, VAEs, steps, and seed were unchanged.

Modal execution used the established test contract: `comfyui.image`, volume
`hf-hub-cache-ref2va-lipsync`, `RTX-PRO-6000`, ComfyUI `0.39.0`, Torch
`2.10.0+cu130`, FP16 video VAE, FP32 audio VAE, and dense/default attention.

## Results

| Pair | Result | Decision |
|---|---|---|
| Hemsworth + DemoDay15 | Baseline and score bias are visually almost identical. Score-bias mouth-vs-baseline MAE was `1.591` overall, `1.489` at event windows, and `1.664` off-event; the change was not event-localized. | Baseline preferred. |
| Titanic Leo + Output 8 | Near-identical articulation and preservation. Score-bias mouth-vs-baseline MAE was `1.493` overall; upper-face and background differences were comparable in event and off-event windows. | Baseline preferred. |
| Tom Holland + Rap God | Score bias produced the largest arm difference (`2.436` mouth, `2.237` background), but the difference was broad rather than a cleaner event response. | Baseline wins. |
| Tom Holland + Love2 | The arm difference was flat across events and off-events (`2.186` vs `2.181` mouth). | Baseline wins narrowly. |

The exact machine-readable reports are in each local comparison directory as
`arm_difference_metrics.json`. The comparison metric measures only the change
between arms. It is not a phoneme score, and without a neutral arm it cannot
prove causal audio separation.

## RDJ exception

The native RDJ source was kept at 1920x1080/29.97 fps and the graph output was
set to 960x544. The 5.679-second fitted Despacito WAV required the corrected
H3 duration field and a 141-frame H3 target. Exact audio lock passed after that
correction, but dense 960x544 denoising reached only step 4/25 after roughly
eight minutes and hit the existing runner sampling timeout before a video was
downloaded. This is a compute/time boundary, not a quality verdict. No
lower-resolution substitute was run.

## Final decision

The fixed native score-bias intervention is rejected as a production
replacement. It changes the trajectory but does not show repeatable,
event-localized, visually superior articulation on the completed pairs. Keep
the accepted dense Ref2VA baseline and do not turn this result into a score,
window, block, strength, routing, or reference-competition sweep.
