# MiniMax H3 Ref2VA Lipsync — Final Current-Weight Audit

> **Historical-document notice — 2026-12-18:** This audit records the
> 2026-12-13 research decision. Its production-default wording is historical
> and is superseded for ordinary output by
> `REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md` and
> `REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md`. The dense path
> remains the control/regression lane; fixed Score Bias 2 + AlignRestore is the
> selected ordinary lane. Do not treat this audit as a new work order.

Date: 2026-12-13
Scope: native Ref2VA, current production checkpoint/runtime, exact supplied WAV
Decision status: current-weight heuristic investigation closed

## Executive decision

The final current-weight experiment was a bounded native time-local audio-key
score/logit bias. It was run on Titanic Leo + Tom Cruise and then replicated on
the correct 448x864 Hemsworth portrait + DemoDay15 case.

The result is mixed, not a breakthrough:

- Titanic: negative. The bias increased broad off-event mouth motion and did
  not improve event localization.
- Hemsworth portrait: narrow, source-specific positive. The target showed
  stronger event-correlated mouth movement than the accepted baseline while
  identity, upper face, and background remained stable. Source-mouth deviation
  was also higher.

At the time of this 2026-12-13 audit, the accepted dense Ref2VA workflow
remained the production default. The Hemsworth score-bias output was retained
as a case-specific experimental alternative, not promoted globally. The later
operator-reviewed 2026-12-17 edge-case batch selected fixed Score Bias 2 plus
AlignRestore for ordinary output; the dense path remains the control. No more
current-weight heuristic sweep is justified. Material improvement still
requires new learned conditioning, a matching trained audio adapter/checkpoint,
or a new model path.

## Locked production baseline

The accepted reference is:

```text
official minimax_h3_ref2va_pruned_int8_convrot.safetensors
FP16 video VAE + FP32 audio VAE
dense/default attention
25 steps, res_multistep sampler, simple scheduler, denoise 1.0
seed 424242
LipForcing latent mask + exact audio lock
MiniMaxH3AudioReferenceCoupling
  audio_strength=.05
  reference_strength=.15
  blocks 25..49
  normalized residuals
  audio-energy gate enabled
  reference subtraction steps 0..100
no LoRA or acceleration adapter
```

The current coupling seam is a post-attention runtime heuristic on editable
target-video rows:

```text
stock attention output
  + .05 * normalized(target-audio -> editable target-video residual)
  - .15 * normalized(moving-reference -> editable target-video residual)
```

The learned checkpoint does not expose a separately indexed speech-to-mouth
module. Articulation is distributed through the joint transformer, audio/video
projections, attention heads, AdaLN, and later DiT blocks. The full transformer
payload is not locally available; the local production checkpoint is a Git-LFS
pointer. Learned head specialization, audio-value directions, and quantization
behavior are therefore not claimed from filenames, shapes, or index parity.

## Ideas considered and final status

### 1. Native time-local audio-key score/logit bias — tested and closed

Mechanism: after H3 Q/K RMSNorm and rotary embedding, before the native joint
softmax, add one bounded Gaussian time-local bias to audio-key logits for
editable target-video queries only. The tested operation was:

```text
2.0 * exp(-0.5 * (abs(t_key - t_query) / 8.0)^2)
```

It applied to `cond_audio` and the first 160 target-audio time positions; the
18-position target-audio tail was excluded. Preserved rows, H3 rotary
positions, native attention, reference subtraction, coupling strengths,
sampler, seed, and blocks 25..49 were unchanged.

Why it was defensible: corrected native measurement showed editable audio mass
was weak and diffuse, with target-dependent signal but no mouth-specific
selection. The bias was therefore one bounded mechanism test, not a strength or
window sweep.

Status:

- Titanic: rejected. Whole mouth target-neutral MAE increased `8.860 -> 9.747`;
  event MAE `8.853 -> 9.162`; off-event MAE `8.867 -> 10.263`; target-source
  mouth MAE `9.708 -> 10.811`.
- Hemsworth/DemoDay15: conditionally positive. Event frames were
  `8,18,32,44,59`; target-source mouth MAE was `8.457` event versus `8.013`
  off-event, compared with accepted-baseline `7.889` versus `7.775`.

The cross-source disagreement means the operation is source-dependent, not a
reliable current-weight solution. Do not sweep amplitude, time scale, windows,
blocks, routing, or normalization.

### 2. Per-block audio-energy-gate refresh — dropped

Mechanism: include `block_index` in the energy-gate cache key so each H3 block
reprojects its own audio-value energy instead of reusing a cache keyed only by
sampler sigma.

This was a confirmed implementation defect and the smallest original
Candidate-A correction. It was attempted through the existing runtime path but
the execution/memory failure produced no completed target/neutral quality
verdict. It is not evidence that the patch improves quality, and it is not to
be reopened after the score-bias result. Further gate variants would be tuning.

### 3. Native reference-key competition control — not run, intentionally closed

Mechanism: attenuate or otherwise control `ref_img`/reference-audio key logits
before the native softmax, with normal renormalization. This is distinct from
the existing post-attention subtraction of the moving-reference output.

It is technically a real seam, but the local evidence did not establish
reference competition as the dominant failure. The current residual already
changes the reference/audio balance after softmax, while native audio mass was
weak and diffuse. After the negative Titanic score test and only conditional
Hemsworth result, choosing a reference-key scale would be unsupported tuning.
Close this branch unless new tracing or new weights provide direct evidence.

### 4. Post-attention residual normalization/subtraction — identified as a
likely weakness, not another experiment

Independent normalization makes a weak audio residual look like a full
replacement direction and can create generic mouth regeneration. Reference
subtraction can also fight native joint competition. This explains the observed
neutral mouth motion and source drift better than a missing audio path.

Changing residual gain, normalization, reference strength, or block schedule
would be parameter search without a new learned signal. The accepted `.05/.15`
configuration remains the regression reference.

### 5. Later-block overwrite — plausible but not actionable

The coupling occurs before `out_proj`, AdaLN-gated residual/MLP, and later DiT
blocks. Those stages can suppress, rotate, or overwrite an injected direction.
The native trace showed audio mass falling late, but did not prove that a useful
mouth direction was overwritten. A block schedule chosen without that proof
would be guesswork. The score-bias test did not provide evidence strong enough
to justify such a schedule.

### 6. Wrong audio-token time mapping — largely ruled out

Guide and target audio share the H3 rotary time origin over their common span;
video/audio nearest-time error is at most one-third of an H3 time unit. The
target path has 178 latent audio positions, including an 18-position tail;
the guide has 160 positions. No gross rotary-clock failure was found. The
tail was explicitly excluded from the tested bias. A subtle learned timing
issue cannot be ruled out, but it is not a supported next experiment.

### 7. Missing mask propagation — ruled out for the accepted path

The patched rerun proved the LipForcing mask reached H3: video mask mean
approximately `0.1126`, nonzero fraction approximately `0.1350`, and audio edit
mask zero. The earlier null-mask trace was a deployment mismatch, not evidence
for changing mask geometry.

### 8. Missing target-audio conditioning or wrong residual direction — not the
primary cause

The packed Ref2VA path contains both guide `cond_audio` and target audio. The
runtime residual uses target audio in the correct target-to-video direction.
Target-dependent audio mass and target/neutral mouth differences prove that
audio is not entirely absent. The problem is weak/diffuse usable articulation,
not an empty audio path.

### 9. Generic backend, VAE, sampler, LoRA, resolution, crop, or strength
changes — out of scope and closed

These branches were already ruled out, rejected, or explicitly locked by the
production handoff. They do not isolate the remaining H3 tensor mechanism and
must not be reopened as a way to search around the negative score-bias result.

## Measurement and execution record

The first native attention diagnostic failed because it allocated too much
measurement state and initially contained real tracer bugs. Value-group
sequence indexing, full FP32 K/V copies, and callback error handling were
corrected. The repeated smoke still lost the ComfyUI worker; the available logs
did not prove hard OOM versus CUDA-kernel or process termination. A streaming
per-query log-sum-exp measurement was then completed with native-parity error
below `.00171` at selected points. This established the weak/diffuse audio
mass evidence used to justify exactly one score-level test.

The final score-bias renders ran on the existing Modal Volume with ComfyUI
`0.39.0`, Torch `2.10.0+cu130`, RTX-PRO-6000, dense PyTorch attention. Both
target and same-seed neutral histories completed and outputs were downloaded.
No production graph was changed.

## Final artifact and comparison

The operator-supplied baseline
`/Users/yuvraj/Downloads/hemsworth-demoday15.mp4` is byte-for-byte identical to
the archived accepted baseline, SHA256:

```text
2382fcec10e93de6683dcbefff9f951b0dd05f16a02b123edf20a024d2ce0cf6
```

Final labeled comparison in this repository:

```text
docs/evidence/hemsworth_demoday15_baseline_vs_score_bias.mp4
```

Supporting evidence in this repository:

```text
docs/evidence/hemsworth_demoday15_event_grid.jpg
docs/evidence/hemsworth_metrics_summary.json
docs/evidence/hemsworth_bias_config.json
docs/evidence/titanic_bias_config.json
docs/evidence/titanic_bias_runtime.json
```

Subjective five-star review for this case:

| criterion | accepted baseline | score-bias target |
| --- | ---: | ---: |
| lip-sync responsiveness | 3/5 | 4/5 |
| mouth naturalness/texture | 4/5 | 4/5 |
| identity/preservation | 4.5/5 | 4.5/5 |
| overall case result | 3.5/5 | 4/5 |

These are engineering review labels, not phoneme or lip-reading metrics.

## Future-agent stop rule

For the exact Modal Volume, GPU, Torch/CUDA pins, correct input contract,
failed-attempt distinctions, prompt ids, output inventory, and no-restart
preflight, read
`MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`.

The timestamped-transcript branch was tested through the manually timed V4-style
prompt probe documented in
`REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`. It used the correct transcript
for each exact input WAV and was rejected because it did not improve lipsync and
added generic-motion/regression risk. No additional transcript test is needed
or authorized; this does not reopen the closed score/gate/reference/routing/
residual branches.

Do not start Modal, Colab, Chrome, or another render for current-weight Ref2VA
lipsync based only on this document. The operator has authorized one fixed
cross-video baseline-vs-score-bias selection test, documented in
`REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md`; it is not a
permission for score-scale, time-window, routing, gate, reference, transcript,
or other heuristic sweeps. Do not infer a new hypothesis from a plausible frame
or aggregate MAE. After that selection test, the current-weight branch is
closed again.

Reopen only if the scope changes to one of the following:

1. a new trained Ref2VA checkpoint or matching audio adapter;
2. a new learned conditioning/training objective;
3. a genuinely new model path with an explicit regression protocol.

Any reopened investigation must create a new run root, preserve the accepted
dense baseline, use target plus same-seed neutral controls, and state one
falsifiable tensor-level change before GPU execution.
