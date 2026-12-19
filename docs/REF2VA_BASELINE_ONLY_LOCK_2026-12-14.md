# Ref2VA baseline-only execution lock — 2026-12-14

Status: **HISTORICAL CONTROL LOCK. The only permitted current-weight Ref2VA
baseline-control path is the
accepted dense baseline.**

This document is retained for baseline controls and regression provenance. It
does not override the operator-selected ordinary-output lane documented in
`REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`.

This lock supersedes any older runbook sentence that tells an agent to invoke
the score-bias runner, set `H3_SCORE_BIAS_*` variables, use
`score_bias_identity.py`, or interpret a `score_bias/` directory as a normal
baseline. No inference is run while updating this document.

## Production path

Use only the accepted native Ref2VA configuration:

```text
checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE: minimax_h3_video_vae_fp16.safetensors
audio VAE: minimax_h3_audio_vae_fp32.safetensors
attention: dense/default PyTorch attention
steps: 25
sampler: res_multistep
scheduler: simple
denoise: 1.0
seed: 424242
LipForcing latent mask: enabled
MiniMaxH3ExactAudioLock: enabled, overflow_policy=error
MiniMaxH3AudioReferenceCoupling: audio .05, reference .15, blocks 25..49
coupling residual normalization: enabled
audio-energy gate: enabled
audio routing: global, time window 0
reference routing: ref_img, subtraction steps 0..100
LoRA/acceleration adapter: none
score/logit bias: absent
```

The fixed coupling above is part of the accepted baseline. “Baseline-only”
does not mean removing that accepted coupling node; it means keeping it fixed
and adding no score-bias operation or other experimental attention patch.

## Canonical video-loader and canvas rule

Construct new graphs with the normal VideoHelperSuite `VHS_LoadVideo` node.
Set both `custom_width` and `custom_height` to the desired 32-aligned H3
canvas and wire the single `IMAGE` output directly to:

```text
MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0
LipForcingMask.images
source-preservation VAEEncode.pixels
```

Keep the VHS embedded audio disconnected; use the exact fitted WAV through
`LoadAudio -> MiniMaxH3TimedAudio -> MiniMaxH3ExactAudioLock`. Never wire VHS
`IMAGE` to `GetVideoComponents.video`, and never use `VHS_LoadVideoFFmpeg` or
`VHS_LoadVideoPath` for this workflow. The full dependency pins, Colab setup
cell, mask-layout compatibility patch, and center-fit/crop behavior are in
`docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`.

This loader rule changes how the target canvas is prepared; it does not change
the accepted baseline settings above. With both custom dimensions set, VHS
center-fits and can remove a small horizontal edge strip when aspect ratios
differ. Record the source/canvas geometry and `ffprobe` output for every run.
The older ImageScale source-fit graph is historical evidence, not the default
workflow.

## Permanent score-bias rejection

The native time-local audio-key score/logit bias is closed and rejected for
the current weights. The completed Titanic and cross-video evidence did not
show a repeatable event-localized improvement; the one narrow Hemsworth result
was source-specific and did not justify replacing the baseline. The branch is
not a pending candidate, fallback, or optional enhancement.

Therefore future agents must not:

- invoke `modal-comfyui/h3_score_bias_check.py`;
- invoke `modal-comfyui/h3_score_bias_selection.py`;
- import or inject `score_bias.py`, `score_bias_identity.py`, or
  the committed `score_bias.py` hook;
- set `H3_SCORE_BIAS_*` or `H3_SCORE_BIAS_ACTIVE` variables;
- add a pre-softmax score/logit bias, second attention call, or biased additive
  mask to the native H3 path;
- label an output as baseline if its manifest contains score-bias settings;
- spend Modal credits on score-bias reruns, amplitude/window sweeps, or
  score-bias comparisons.

The score-bias scripts, dated run directories, and result documents remain in
the workspace only as an audit trail explaining why the branch was rejected.
They are historical evidence, not runnable production tooling. A historical
artifact under `score_bias/` must be labelled score-bias or rejected; it must
never be used as the accepted baseline reference.

## Future baseline run requirements

For any explicitly authorized render, use a baseline-only runner/graph that
does not load a score-bias module. If the available runner is only
`h3_score_bias_check.py` or requires score-bias environment variables, stop at
preflight and report the tooling mismatch; do not translate it into a
“disabled” score-bias run and do not queue inference.

The baseline manifest must prove:

1. the accepted checkpoint, VAEs, sampler, seed, mask, coupling values, and
   dense attention backend;
2. no score-bias module or score/logit operation was loaded;
3. no `H3_SCORE_BIAS_*` configuration was supplied;
4. live `/system_stats`, `/queue`, and `/object_info` match the validated
   Modal contract;
5. the exact fitted PCM16 mono 32-kHz WAV and source basename were staged;
6. completed `/history/<prompt_id>` status and a downloaded MP4 exist.

Routine production output is target-only. A neutral control is separate
diagnostic evidence and is not a second production candidate; use one only if
the operator explicitly asks for it or a new causal claim is authorized.

## Validated Modal contract

Reuse the existing code-defined image and pre-populated Volume only:

```text
image: modal-comfyui/comfyui.py:image
Volume: hf-hub-cache-ref2va-lipsync
GPU: RTX-PRO-6000
ComfyUI: v0.39.0
Torch: 2.10.0+cu130
profile: COMFY_PROFILES=h3
attention: dense/default
```

Do not create a second image, install another ComfyUI, change CUDA/GPU, stop
or restart a live worker, or use a generic/latest image to work around a
preflight mismatch.

## Runner provenance correction — 2026-12-15

The checked-in `modal-comfyui/h3_ref2va_baseline.py` is an intended clean
runner, not a validated successful runner. Its Chris Evans 720p attempt passed
preflight and then aborted at first denoise with native
`c10::AcceleratorError: CUDA error: invalid argument` from the CUDA allocator;
its diagnostic retry also failed and produced no MP4. Do not claim it produced
the accepted results or use it for a new render until that runtime failure is
resolved.

The recent outputs classified as baseline behavior were produced by the older
working `h3_score_bias_check.py` controller with `score_bias_identity.py` and
the prompt-file no-op path. Their saved manifests record
`score_bias_enabled=false`, `bias=0.0`, and `time_scale=0.0`, so the native
attention behavior was unchanged. This explains the historical results but
does not make that controller a clean baseline-only implementation. The
score-bias branch remains rejected; no future agent may silently use the old
controller as if it were the clean runner.

The exact weight setup is `modal-comfyui/scripts/populate_ref2va_volume.py`.
The image/dependency setup is `modal-comfyui/comfyui.py`. The current
execution gap and the commands used for both are recorded in the consolidated
2026-12-15 ledger.

## Recent provenance correction

The 720-pixel Chris Evans output and the near-1080-pixel Chris Evans output
created on 2026-12-14 were run through the historical score-bias controller,
but their saved manifests record the identity/no-op configuration
(`score_bias_enabled=false`, `bias=0.0`, `time_scale=0.0`). Therefore they are
**native baseline behavior with historical transport provenance**, not clean
baseline-only runner outputs. Keep that distinction in their labels: they may
be used as behavior-equivalent baseline evidence, but they must not be called
proof that the clean runner worked, and they must not be used to reopen the
score-bias branch.

The next authorized render, if any, must be a fresh baseline-only run with a
new dated run directory and an explicit baseline manifest. No render is
authorized by this documentation change.

## Optional Pika Ref2VA adapter status — 2026-12-15

The native ComfyUI adapter
`pika_h3_flex_ref2va_comfy_bf16.safetensors` from
`Pika-Labs/Pika-H3-Flex` is a pending, separately scoped candidate. It is not
part of the baseline, has not yet been tested in this H3 workflow, and must
not be loaded into an ordinary production render. Its exact revision,
Volume-staging command, and test criteria are in
`REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`, Section 13.

The adapter should not be tested by blindly adding it to the accepted
25-step graph: the publisher's ComfyUI guide specifies strength `1.0` and a
Pika six-NFE schedule. First test it, if authorized, as a separate
704/768-class Ref2VA compatibility smoke. Do not combine the first adapter
test with the known 1080-class resolution problem.
