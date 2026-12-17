# Ref2VA lipsync cross-chat handoff — 2026-12-14

This is the short operational source of truth for the next chat. It records
what is finished, what is production, what is closed, how the validated Modal
path was run, and the provenance audit of the latest RDJ outputs. It is not a
new experiment plan.

The later 2026-12-15 consolidated ledger is
[`REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md).
Use it for the newer Chris Evans, RDJ, direct-VHS, 1504x1088/1248x704, and
30-second Discord results and for the complete source/audio inventory. This
file remains the compact Modal and stop-rule record.

## Current decision

The operator selected fixed Score Bias 2 plus notebook-parity post-decode
mouth compositing/`AlignRestore` for ordinary output on 2026-12-17. The dense
native Ref2VA workflow remains the control/regression reference. Score Bias 2
was selected because it gives stronger, more useful movement on difficult edge
cases; easier videos are generally neck-and-neck. The operator's RDJ
Discord/Despacito review favored Score Bias 2 over the weak baseline comparison
with little or no visible lip movement. This is a visual selection verdict,
not phoneme-level timing proof and not a Jude + Rap God fix.

The fixed selected values are bias `2.0` and H3 time scale `8.0`. The selected
runner is `scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py`;
the dense baseline + postprocess runner remains the control.

Do not spend more GPU time on score-bias amplitudes/windows, reference-key
competition, gate refresh, routing, residual normalization, strength, block or
step schedules, generic attention backends, LoRA, VAE swaps, transcript
variants, or resolution sweeps. A material new result requires a new trained
checkpoint, matching audio adapter, learned conditioning objective, or a new
model path.

The retired one-shot score-bias branch remains rejected for execution.
Historical score-bias scripts, environment variables, and `score_bias/`
artifact paths must not appear in a baseline-control command. Use only the
selected persistent Score Bias 2 runner for ordinary selected outputs, and the
persistent baseline runner for controls. The selected-lane record is in
`REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`.

The timestamped transcript used in the V4-style prompt probe was correct for
the exact input audio. That branch was rejected because the prompt did not
improve lipsync and introduced generic-motion/regression risk. It was not
rejected because the transcript timestamps were inaccurate. Do not reopen it.

Color correction is explicitly out of scope. The mild H3 VAE/output
brightness-transfer shift remains a historical observation only. Do not spend
Modal credits or engineering time on BT.709 retagging, luma calibration,
player metadata, VAE changes, or display debugging while working on lipsync.

## Production baseline

Keep every item below fixed for an ordinary target render:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- dense/default PyTorch attention;
- 25 steps, `res_multistep`, `simple`, denoise `1.0`, seed `424242`;
- LipForcing latent mask and `MiniMaxH3ExactAudioLock`, with
  `overflow_policy=error`;
- `MiniMaxH3AudioReferenceCoupling`: audio `.05`, reference `.15`, blocks
  `25..49`, normalized residuals, energy gate enabled, global audio routing,
  zero time window, `ref_img` reference routing, reference subtraction steps
  `0..100`;
- no LoRA and no acceleration adapter.

For a routine target-only output, a neutral control is not required. Use a
same-seed neutral only for a new causal or engineering claim. A queued prompt,
app id, local commit, or plausible graph is never run evidence: require a
successful completed history and a downloaded MP4.

## Validated Modal contract

Reuse the existing path. Do not create a new image, install a second ComfyUI,
change CUDA, move the VAE to CPU, use low-VRAM mode, stop a live worker, or
invent a restart operation.

### Exact runtime

- Modal Volume: `hf-hub-cache-ref2va-lipsync`;
- GPU: `RTX-PRO-6000`;
- ComfyUI: `0.39.0`;
- Python: `3.12.x`; historical 2026-12-13 artifacts reported `3.12.10`,
  while the live 2026-12-14 direct-VHS schema smoke reported `3.12.6`; verify
  `/system_stats` for every run;
- Torch: `2.10.0+cu130`;
- attention: dense/default PyTorch;
- private Comfy API inside the function: `127.0.0.1:8188`.

### Exact image and dependencies

There is no stable image tag to substitute. The tested image is the code-built
`image` object defined in:

`/Users/yuvraj/Desktop/minimax_h3/modal-comfyui/comfyui.py`

The old runner imported that object from
`modal-comfyui/h3_score_bias_check.py`, but that score-bias transport is now
retired and must not be invoked. A future baseline-only transport must import
the same image object without loading any score-bias implementation. Its H3
build contract is:

```text
modal.Image.debian_slim(python_version="3.12")
apt: git git-lfs libgl1-mesa-dev libglib2.0-0 curl wget axel ffmpeg
ComfyUI v0.39.0
CUDA 13.0
Torch 2.10.x+cu130
torchao 0.16.x
torchvision 0.25.x
torchaudio 2.10.x
torchcodec 0.10.x
cupy-cuda13x
```

The image sets the H3 Torch stack before Comfy's install and uses
`--skip-torch-or-directml`; this is why the `MODAL_PIN_COMFY_TORCH=true`
environment flag matters. The H3 model and LipForcing assets are already on
the Volume. Do not download weights again during a normal inference.

The script that populated that Volume was
`modal-comfyui/scripts/populate_ref2va_volume.py`. It uses Hugging Face
`snapshot_download` for the Ref2VA checkpoint, Qwen encoder, FP16 video VAE,
and FP32 audio VAE, stages the fixed LipForcing mask and InsightFace detector
files, writes `h3_ref2va_model_manifest.json`, and commits the Volume. The
image/dependency setup remains `modal-comfyui/comfyui.py`; the intended clean
runner is `modal-comfyui/h3_ref2va_baseline.py`.

That clean runner was attempted and failed at first denoise with native CUDA
`invalid argument`, so it is not the runner that produced the accepted recent
outputs. Those outputs were produced by the historical score-bias controller
with `score_bias_identity.py` and a manifest-proven no-op. Keep this as
provenance only; do not call the old controller a clean baseline runner.

The optional Pika native Ref2VA adapter is now staged in the same Volume for a
future, separately labelled test:
`pika_h3_flex_ref2va_comfy_bf16.safetensors`. It is not part of the baseline
and has no completed render. Do not combine its first compatibility smoke with
the known 1080-class quality problem; follow Section 13 of the consolidated
ledger for the publisher's six-NFE sampling contract and rejection criteria.

Use these environment values together:

```text
COMFY_PROFILES=h3
COMFY_VER=v0.39.0
MODAL_PIN_COMFY_TORCH=true
MODAL_DOWNLOAD_MODELS=false
MODAL_SKIP_BANDIT=true
MODAL_GPU=RTX-PRO-6000
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync
```

### Runner sequence

#### Historical working path — provenance only

The recent completed batches were produced by
`../scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py` and
`../scripts/run_ref2va_two_long_discord_baselines_20261215.py`. Each invoked
`uv run modal run h3_score_bias_check.py` from `modal-comfyui/`, using
`score_bias_identity.py`, a prompt-file no-op configuration, the
`hf-hub-cache-ref2va-lipsync` Volume, and the fixed H3 image/runtime. The
saved manifests prove native baseline behavior only when they contain
`score_bias_enabled=false`, `bias=0.0`, and `time_scale=0.0`, alongside
completed history and a downloaded MP4. This is the exact historical path that
worked; it is not a clean baseline-only runner and is recorded for provenance,
not for new execution.

Use only a baseline-only transport. Do not invoke
`modal-comfyui/h3_score_bias_check.py`, use `score_bias_identity.py`, or set
`H3_SCORE_BIAS_*`. If a baseline-only transport is unavailable, stop before
preflight rather than converting the retired score-bias path into a disabled
mode. Stage a flat input directory containing only the exact graph basenames
for the source video and fitted audio. Do not put Mac paths into the remote
graph.

Before `/prompt`, save and inspect `stats.json`, `queue.json`, `schemas.json`,
`graph_api.json`, `baseline_manifest.json`, and `hashes.json`. Verify the live
`/system_stats`, `/queue`, and `/object_info`, the H3 node schemas, input
basenames, exact audio-lock sample count, and 32-pixel output dimensions.
After submission, wait for `/history/<prompt_id>` with completed/success status,
then stream the MP4 through the existing 512-KiB part transfer and verify the
assembled file with `ffprobe`.

For quality review, follow Section 12 of
`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`: verify the exact
fitted WAV, generate five RMS event windows with
`scripts/render_h3_audio_event_sheets.py`, use
`scripts/compare_h3_audio_events.py` only with geometry-appropriate regions,
and review the full video plus each event window at normal speed. Use
`scripts/compare_h3_baseline_score_bias.py` only to reproduce the archived
historical arm-to-arm matrix; it has no neutral control and is not a
phoneme/lipsync scorer.

For a 107-frame/24-fps, 4.458333-second graph, Exact Audio Lock's usable H3
timeline is 142,400 samples at 32 kHz. Preserve the audio start. Trim only
excess at the end or pad only trailing silence. Never stretch, loop, or pass
the original overlong file directly to the lock node. Record the fitted WAV
hash.

### Mistakes already made and the fix

1. A generic/latest image and mismatched Comfy/Torch path were tried. They
   were stopped before valid inference. Fix: reuse the code-defined image with
   the pinned version, GPU, Volume, and Torch environment above.
2. The wrong Hemsworth `576x320` derivative was selected instead of the
   normalized `448x864` portrait. It was aborted before sampling. Fix: verify
   source basename, dimensions, frame count, and hash before upload.
3. A saved graph lacked `audio_routing=global`, `audio_time_window=0`, and
   `reference_routing=ref_img`. Prompt validation failed. Fix: validate live
   `/object_info` and restore those fields before submission.
4. A 4.458344-second WAV exceeded the 142,400-sample timeline. Fix: create a
   deterministic 32-kHz PCM16 mono H3-fit file with trailing silence only.
5. An RDJ graph left the duration at four seconds while supplying longer audio.
   Exact Audio Lock rejected it. Fix: fit the audio and graph duration before
   queueing; the corrected RDJ graph completed.
6. A retry reused stale artifacts and local assembly reported missing parts.
   Fix: use a fresh dated run directory for each retry and do not treat stale
   progress/history files as proof.
7. Native attention diagnostics repeatedly killed the worker/returned 502s.
   Several tracer bugs were fixed, but logs never proved hard OOM versus CUDA
   or process termination. The diagnostic is closed; do not revive it for a
   routine output.
8. A nonfatal `NonCausalViT3DDecoder` import warning appeared in the audio-T8
   plugin. It is not used by the accepted H3 graph. Do not rebuild for that
   warning if schema checks and history complete.
9. A one-payload output transfer lost the generator after successful sampling.
   Fix: keep the 512-KiB streaming transfer and local assembly already in the
   runner; this was transport-only, not a model failure.
10. The first low-resolution Tom Holland smoke fed `288x160` frames to the
    detector and failed face detection before denoising. Fix: keep face
    alignment on native frames and resize only the returned mask; use the
    proven RDJ source-fit graph for the completed `960x544` result.

There is no reliable explicit restart path for this deployment. If the live
runtime does not match the contract, stop at preflight and report it. Do not
stop/redeploy/duplicate the worker to force progress.

## RDJ resolution and audio provenance

The historical ImageScale half-resolution graph is
`examples/ref2va_rdj_halfres_source_fit_api.json`. It keeps the source at
`1920x1080`, uses built-in `ImageScale(crop="disabled")` on the source
preservation branch before VAE encoding, runs LipForcing alignment on native
frames, resizes only its returned mask with `nearest-exact`, and leaves the
native reference-video branch intact. `960x544` is the selected H3 canvas;
exact half would be `960x540`, but 540 is not 32-aligned. No source pixels are
cropped; the full content is uniformly about `0.74%` taller than exact half.

### RDJ Rap God — completed target

The completed output is:

`runs/ref2va_resolution_rdj_halfres_rapgod_20261214/deployed_existing_function/target.mp4`

Provenance is proven by the completed history, graph, and hash manifest:

- prompt `931b2782-50ca-4126-8ff2-a583f6a1cb13`;
- source hash `074a5e51107dcd821788675dbee1f455cb23b38ddbdd9ebd385d654e3d7ef58d`;
- fitted audio `inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav`;
- fitted audio hash `2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6`;
- source cleaned vocal hash `70cbcbc140a6bbf003e2ac23847ed2a4b6118b96332feb0c8b936dc5bb1c9bc6`;
- output: `960x544`, 24 fps, 107 frames, 4.458333 seconds;
- the MP4 audio, decoded to mono 32 kHz, correlates `0.9999324` with the
  fitted cleaned WAV at zero lag. The difference is AAC encoding, not a
  different input audio.

Visual event review against the cleaned Rap God RMS peaks at approximately
frames `6, 14, 29, 39, 52` shows the output opening/closing around the main
energy events and preserving identity, framing, and facial structure. It is
not a phoneme score: the render also holds a partly open mouth through some
lower-energy intervals, so it should be described as plausible audio-driven
motion, not proven word-level Rap God alignment.

### RDJ cleaned Despacito — completed target

The clean-audio half-resolution output is:

`runs/ref2va_resolution_rdj_halfres_20261214/deployed_existing_function/target.mp4`

Its graph uses `dspacito_vocals_from3s_4p45_32k_mono.wav`, hash
`6deb000abc396cf4699575142e71c95859684c92b83243273d801d25527d82e1`, and
completed prompt `97072dae-c201-4ade-8534-9ab39616f032`. Its decoded MP4 audio
correlates `0.9997468` with that cleaned WAV at zero lag. The output is also
`960x544`, 24 fps, 107 frames, and 4.458333 seconds.

The older site asset
`site_lipsync_approved/dist/assets/rdj-despacito-melband-cleaned.mp4` is a
separate full-resolution `1920x1072` output and is byte-identical to
`runs/ref2va_new_modal_account_melband_rdj_despacito_from3s_20261213/score_bias/baseline_target.mp4`.
Its extracted MP4 audio also correlates `0.9997468` with the cleaned WAV, so
that site asset really is a cleaned-audio output. The older 23-step full-size
artifact in
`runs/ref2va_score_bias_selection_20261213_rdj_despacito_23step_rdj_despacito/`
is a different run: its graph and hash manifest use
`rdj_despacito_from3s_4p450000s_32k_mono.wav` (hash
`2839f691059428dbb6bbc91f3abb2479a6485c403cf1a6903694152a8236b2166`), and
its decoded audio correlates `0.9997689` with that uncleaned fitted source but
only `0.5282636` with the MelBand-cleaned WAV. Do not conflate those two
full-size Despacito artifacts.

### Was there an older full-resolution RDJ Rap God run with cleaned audio?

No completed full-resolution RDJ Rap God run is present in the local evidence.
The only older RDJ Rap God record is
`runs/ref2va_rdj_rap_god_800x448_20261213/score_bias/`: it contains a queued
prompt response and a graph referencing `rdj_rap_god_cleaned_32k_mono.wav`,
but it has no completed history and no MP4. It was also an `800x448` attempt,
not full resolution. Therefore the correct conclusion is **not proven and
must be treated as not run**. The first completed RDJ Rap God render using
cleaned audio is the 2026-12-14 `960x544` target listed above.

## Direct VHS lower-resolution workflow — 2026-12-14

The later direct-VHS test is a separate workflow from the ImageScale graph
above. Normal `VHS_LoadVideo` returns `IMAGE` and was wired directly to
Ref2VA reference video, LipForcing, and source-preservation VAE. It was never
connected to `GetVideoComponents`, which expects native `VIDEO`; the first
draft failed validation for that type mismatch. VHS embedded audio was left
unused, and the exact fitted external WAV remained on the
`MiniMaxH3ExactAudioLock` path.

The completed direct-VHS outputs are:

- Tom Holland + cleaned Despacito at `1248x704`, prompt
  `6fca21f7-9d23-4ca3-89cd-73995953617a`;
- RDJ + cleaned Despacito at `960x544`, prompt
  `7203730d-1a40-4dfa-9454-39533f684df1`.

Tom `288x160` failed before denoising at LipForcing face detection; it is not
a quality result. The direct-VHS crop audit found 4 source pixels per side for
Tom and 7 per side for RDJ, with no top/bottom crop. Direct VHS is the
canonical operational loader for new target-canvas graphs because all H3 image
branches receive one target-canvas image, but it is not a proven lipsync
improvement. Read `docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`,
`docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`, and
`docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md` for
the full distinction and the unresolved high-resolution issue.

## Stop rule for the next chat

Do not launch a render merely to fill an evidence gap. If a new request is
only routine production output, reuse the fixed baseline and the validated
Modal contract. If it claims a lipsync improvement, require one isolated
changed tensor operation, exact audio-event evidence, completed history and
output, and a blunt accept/reject result. Otherwise stop: the current-weight
Ref2VA path is at its practical heuristic limit.
