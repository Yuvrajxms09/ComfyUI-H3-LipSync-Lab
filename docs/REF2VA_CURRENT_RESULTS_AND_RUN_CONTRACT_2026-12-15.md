# Ref2VA lipsync results, provenance, and run contract — 2026-12-15

This is the consolidated handoff for the current MiniMax H3 Ref2VA lipsync
work. It records the source/audio inventory, the baseline recipe, the Modal
execution path, the resolution findings, the completed long-duration tests,
and the provenance corrections needed to keep historical score-bias outputs
from being mistaken for baseline outputs.

It is a documentation record, not a new experiment plan. No inference was
run while writing this file.

The operator-selected RDJ Despacito cutoff and future partial-run rules are
recorded in `REF2VA_RDJ_DESPACITO_PARTIAL_RUN_2026-12-15.md`. The RDJ Rap God
and Chris Evans Despacito comparisons remain operator-review media only; do
not document a bad interval for either until the operator identifies it.

## Executive status

The dense native Ref2VA baseline remains the fixed control/regression path. On
2026-12-17 the operator selected the fixed Score Bias 2 + notebook-parity
post-decode `AlignRestore` lane for ordinary future outputs because it gives
stronger, more useful movement on difficult edge cases. Baseline and Score Bias
are generally neck-and-neck on easier videos. The operator's RDJ
Discord/Despacito review judged Score Bias 2 materially more useful, while the
weak baseline comparison showed little or no visible lip movement. This is a
visual selection verdict, not phoneme-level timing proof and not a claim that
Score Bias repairs Jude + Rap God.

The selected ordinary-output path is:

```text
official minimax_h3_ref2va_pruned_int8_convrot.safetensors
FP16 video VAE + FP32 audio VAE
dense/default attention
25 steps, res_multistep sampler, simple scheduler, denoise 1.0
seed 424242
LipForcing latent mask + exact external WAV lock
MiniMaxH3AudioReferenceCoupling:
  audio_strength=.05
  reference_strength=.15
  blocks 25..49
  normalized residuals
  audio-energy gate enabled
  global audio routing, time window 0
  reference routing ref_img
  reference subtraction steps 0..100
no LoRA or acceleration adapter
selected Score Bias 2 hook: bias=2.0, time_scale=8.0
postprocess: LipForcingNotebookPostprocess + pinned AlignRestore
```

The canonical LipForcing mask contract is fixed across the Ref2VA baseline
runs:

```text
LipForcingMask:
  fixed_mask_path = weights/mask(1).png
  onnx_provider = CPUExecutionProvider

MVEx_MaskToLatentSpace:
  spatial_method = max
  temporal_method = max
  grow_spatial = 0
  grow_temporal = 0
  compression = auto
```

There is no separate mask-expansion or mask-blur stage in this contract. The
optional notebook-style postprocessor's erosion, Gaussian blur, and soft
paste-back happen after H3 decoding and are not H3 mask growth.

The post-decode notebook-parity path is available on both persistent H3
endpoints. The baseline runner is
`../scripts/run_ref2va_persistent_lipforcing_alignrestore.py`; the explicit
Score Bias 2 counterpart is
`../scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py`. Both
insert `LipForcingNotebookPostprocess` between decoded H3 frames and
`CreateVideo`, using the same fixed mask, mouth-only composite, and pinned
`AlignRestore.restore_img` implementation. The Score Bias 2 runner changes
only the native H3 attention hook (`bias=2.0`, `time_scale=8.0`) and records
that provenance separately. It does not change postprocessing or H3 mask
conditioning. A completed history plus the saved manifest/trace is still
required to prove an active score-bias render; node exposure alone proves
availability, not execution.

The internal 30-FPS H3 generation lane is rejected for production. The short
RDJ + cleaned Rap God 30-FPS run used true internal 30-FPS generation, Score
Bias 2, and notebook-parity AlignRestore, but produced visible
mouth/articulation artifacts and was judged unusable. The additional frames
made motion smoother without producing better audio-timed lip movement. Keep
native 24 FPS as the production contract and do not schedule another 30-FPS
render unless the operator explicitly reopens the FPS question. Full
provenance and the measured short-run metadata are in
`REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md`.

The earlier native time-local score-bias research branch is rejected as a
universal timing fix and remains closed for sweeps. The fixed Score Bias 2
worker is nevertheless the operator-selected output lane for the documented
edge-case quality benefit. The transcript probe is also closed: the timestamped
transcript was correct for the exact input WAV; it was rejected because the
V4-style prompt did not improve lipsync and introduced generic-motion/regression
risk, not because the timestamps were inaccurate. Do not reopen it.

The mild darker-face/color-transfer observation is separate from lipsync and
is out of scope. Do not spend Modal credits on color correction, VAE swaps,
player metadata, or display debugging while working on this task.

The practical result is resolution-dependent but not a proven hard 1080p
software limit:

- the 704/768-class canvases are the safest current Ref2VA quality range;
- the RDJ 960x544 baseline is the preferred RDJ result;
- the same RDJ source produced a valid 1920x1088 render, so high-resolution
  execution is possible;
- RDJ high-resolution Despacito was visibly worse than its lower-resolution
  counterpart, while several other 1080-class sources worked acceptably;
- Chris Evans + cleaned Despacito was better at 704x1280 than at 1088x1920;
- this is a quality-envelope finding, not proof of one fixable 1080p bug.

## 1. What counts as baseline in this ledger

Do not classify an output from its directory name. Several historical
controllers wrote files below a directory called `score_bias/` even when the
identity implementation left native attention unchanged. Conversely, some
older outputs in the same style of directory have a manifest proving that
the score bias was active.

The classification rule is the saved `bias_config.json` plus the graph and
completed history:

| Manifest evidence | Classification |
|---|---|
| `score_bias_enabled=false`, `bias=0.0`, `time_scale=0.0`, identity/no-op implementation, completed target history | baseline behavior, but historical transport provenance |
| `score_bias_enabled=true`, normally `bias=2.0`, `time_scale=8.0` | score-bias artifact; not baseline evidence |
| no completed history or no downloaded MP4 | not a completed result |

The historical baseline-control rule is stricter than the classification:
baseline-control runs must use the checked-in no-op scheduler
`scripts/run_ref2va_historical_noop_baseline.py` or one of its reviewed
sequential wrappers. That scheduler deliberately uses the historical
controller and `score_bias_identity.py` only as transport compatibility, while
hard-setting zero bias and `baseline_target` only. Do not invoke the
controller directly or hand-copy its environment. For selected ordinary
output, use only the persistent fixed Score Bias 2 + AlignRestore runner
documented in `REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`.
If the required scheduler or runner gate is unavailable, stop at preflight.

### Baseline control comparison rule

Before opening or measuring a candidate, inspect its saved manifest and require
completed history and a downloaded MP4. The baseline control requires
`score_bias_enabled=false`; the selected lane requires `score_bias_enabled=true`,
bias `2.0`, time scale `8.0`, and
`postprocess_node=LipForcingNotebookPostprocess`. Compare selected outputs with
the dense baseline control and exact WAV when an A/B is requested; do not infer
either mode from a filename.

Any artifact without a completed history, downloaded MP4, or unambiguous
manifest provenance is excluded from review. The historical selection scripts
and retired one-shot score-bias transport remain closed; use only the
persistent selected runner or the persistent baseline control runner.

## 2. Fixed native baseline and prompt

The model-side coupling remains the accepted runtime patch. On
LipForcing-weighted editable target-video rows it is:

```text
stock attention output
  + .05 * normalized(target-audio -> editable target-video residual)
  - .15 * normalized(moving-reference -> editable target-video residual)
```

This is post-attention residual logic inside the H3 block path. It is not the
rejected native pre-softmax score bias. Later output projection, AdaLN/MLP,
and later blocks remain part of the learned trajectory.

The baseline prompt used by the successful target renders describes one
continuous shot based on the supplied video, keeps the visible subject,
identity, scene, framing, lighting, and camera position, asks the mouth/lips
and jaw to follow the supplied audio's phonemes, pacing, pauses, and ending,
and states that the supplied WAV is the exact final soundtrack. It forbids
invented speech, repeated or omitted words, subtitles, cuts, scene changes,
extra speakers, ambience, Foley, effects, and music. The prompt is support
for the H3 graph; it is not a replacement for the exact audio lock.

For a normal target-only output, use the target arm only. A neutral control is
reserved for a new causal/engineering claim or an explicit request. It is not
required for every routine output that the operator wants to review.

## 3. How the successful baseline runs were prepared

The recurring preparation contract was:

1. Choose a source video and preserve the original file outside the dated run
   directory.
2. Normalize the inference copy to 24 fps and the intended frame count.
   The standard short contract is 107 frames at 24 fps.
3. Prepare an H3-ready external WAV: PCM16, mono, 32 kHz. For the standard
   107-frame contract the exact audio-lock payload is 142,400 samples,
   4.450000 seconds. Preserve the start; trim only excess at the end or pad
   only trailing silence. Do not stretch, loop, or silently pass an overlong
   file to `MiniMaxH3ExactAudioLock`.
4. Use 32-aligned H3 canvas dimensions. With normal `VHS_LoadVideo`, both
   `custom_width` and `custom_height` are set explicitly.
5. Wire the single `VHS_LoadVideo.IMAGE` output to all three image consumers:

   ```text
   VHS_LoadVideo.IMAGE
     -> MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0
     -> LipForcingMask.images
     -> source-preservation VAEEncode.pixels
   ```

   Do not connect that `IMAGE` output to `GetVideoComponents.video`, which
   expects native `VIDEO`. Do not use `VHS_LoadVideoFFmpeg` or
   `VHS_LoadVideoPath` for this graph. Keep the VHS embedded audio output
   disconnected; use the exact external WAV path through:

   ```text
   LoadAudio -> MiniMaxH3TimedAudio -> MiniMaxH3ExactAudioLock
   ```

6. Preserve the fixed checkpoint, VAEs, sampler, seed, coupling, mask, and
   attention backend above.
7. Save the flat remote input basenames, graph, prompt, hashes, schemas,
   queue/system stats, completed history, output MP4, and `ffprobe` metadata
   together under a new dated run root.
8. Treat a completed `/history/<prompt_id>` and a downloaded MP4 as the proof
   of execution. A queued prompt, app id, local graph, or filename is not
   proof.

### Historical no-op schedulers

`scripts/run_ref2va_historical_noop_baseline.py` is the canonical one-case
wrapper for an arbitrary source video/audio pair. It uses the same working
historical Modal transport as the completed batches, but hard-sets
`score_bias_enabled=false`, zero bias/time scale, the identity implementation,
and `baseline_target` only. It accepts `--source`, `--audio`, a reviewed
direct-VHS `--graph-template`, a new empty `--run-dir`, 32-aligned
`--resolution`, and optional `--steps`/`--frames`. It normalizes the source to
24 fps, converts the exact audio to PCM16 mono 32 kHz, records the graph and
manifest, and refuses non-VHS/FFmpeg/component graphs. It must be used for a
new arbitrary input instead of invoking `h3_score_bias_check.py` directly.

The invocation shape is:

```text
python scripts/run_ref2va_historical_noop_baseline.py \
  --source /absolute/source.mp4 \
  --audio /absolute/exact_audio.wav \
  --graph-template /absolute/reviewed_vhs_graph_api.json \
  --run-dir runs/<new_dated_case> \
  --resolution 1248x704 \
  --steps 25
```

The following reviewed sequential scripts preserve the exact recent batch
contracts:

- `scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py` prepared and
  ran four cases sequentially: What Makes People Attractive and TIP TOE at
  1504x1088, then both at 1248x704. It converted each source to 24 fps/107
  frames, copied the fitted cleaned Despacito WAV, changed the graph's VHS
  canvas and H3 width/height together, and waited for each result before the
  next case.
- `scripts/run_ref2va_two_long_discord_baselines_20261215.py` prepared and
  ran the two 30-second 640x360 source clips sequentially. It made 720-frame,
  24-fps silent source copies, converted the first 30 seconds of the Discord
  audio to PCM16 mono 32 kHz, set a 640x352 H3 canvas, and required each
  output before starting the next case.
- `scripts/create_ref2va_vhs_graphs.py` creates the direct-VHS Tom Holland
  graph family; `create_ref2va_vhs_chris_evans_graphs.py` creates the Chris
  Evans canvas graphs; `create_ref2va_vhs_rdj_graph.py` creates the RDJ
  960x544 direct-VHS graph; and
  `create_ref2va_vhs_tom_holland_long_graph.py` creates the long loop smoke
  graph.

The two 2026-12-15 batch entrypoints were invoked from the workspace root as:

```text
python scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py
python scripts/run_ref2va_two_long_discord_baselines_20261215.py
```

Each script prepared its next dated run directory, wrote the graph and prompt
before submission, waited for the current output, checked that the expected
MP4 existed and was non-empty, and wrote `output_ffprobe.json` before moving
on. That sequential behavior is why the four short Despacito cases and the
two 30-second Discord cases did not collide with one another.

### Exact historical Modal command that produced the recent outputs

This is the most important provenance fact in this handoff. The recent
2026-12-15 outputs were produced by these two workspace entrypoints, run one
after another from the repository root:

```bash
python scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py
python scripts/run_ref2va_two_long_discord_baselines_20261215.py
```

Each entrypoint calls the already-working Modal controller from
`modal-comfyui/` through its ordinary, non-detached Modal invocation. The
controller is not a supported standalone command; future agents must run one
of the checked-in schedulers so the gate and provenance marker cannot be
omitted. The batch scripts supplied the following fixed environment:

```text
COMFY_PROFILES=h3
COMFY_VER=v0.39.0
MODAL_PIN_COMFY_TORCH=true
MODAL_DOWNLOAD_MODELS=false
MODAL_SKIP_BANDIT=true
MODAL_GPU=RTX-PRO-6000
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync
H3_SCORE_BIAS_RUN_DIR=<fresh dated run root>
H3_SCORE_BIAS_TEMPLATE_GRAPH=<run root>/graph_template.json
H3_SCORE_BIAS_INPUT_DIR=<run root>/inputs
H3_SCORE_BIAS_OUTPUT_RESOLUTION=<32-aligned width>x<32-aligned height>
H3_SCORE_BIAS_PROMPT_FILE=<run root>/baseline_prompt.txt
H3_SCORE_BIAS_IMPLEMENTATION=modal-comfyui/score_bias_identity.py
H3_SCORE_BIAS_NOOP_BASELINE=1
H3_SCORE_BIAS_NOOP_RUNNER=historical_noop_scheduler_v1
H3_SCORE_BIAS_ARMS=baseline_target
H3_SCORE_BIAS_CASE=<case>_baseline
H3_SCORE_BIAS_FILENAME_PREFIX=<case>_baseline
H3_SCORE_BIAS_MODAL_TIMEOUT=86400
PYTHONUNBUFFERED=1
```

`score_bias_identity.py` returns the stock attention output unchanged. The
prompt-file path makes the controller write `bias=0.0`, `time_scale=0.0`, and
`score_bias_enabled=false`. Therefore a completed artifact from this path is
native baseline behavior when its saved manifest proves those values. It is
not a clean baseline-only implementation: the controller still loads the
retired score-bias seam. This provenance is documented so the transport is
not mistaken for an active score-bias result. The active score-bias branch is
closed; only the checked-in no-op schedulers may use this compatibility
transport, under the pre-image gate.

The two scripts also explain the preparation that mattered operationally:
they created a fresh run root, staged flat remote input basenames, fitted the
external PCM16 mono 32-kHz WAV, rewrote the graph's VHS canvas and H3
dimensions together, queued one target arm, waited for completed history,
downloaded the MP4 in parts, and only then started the next case.

The batch scripts contain the historical `h3_score_bias_check.py` transport
and `score_bias_identity.py` environment variables because that is the only
path that produced the accepted baseline-behavior outputs on this Modal
profile. Their successful outputs are valid only where the saved manifest
proves identity/no-op behavior. Do not hand-copy the environment block:
invoke the checked-in no-op schedulers, which set the hard gate
`H3_SCORE_BIAS_NOOP_BASELINE=1` and the scheduler marker
`H3_SCORE_BIAS_NOOP_RUNNER=historical_noop_scheduler_v1`. The controller
rejects missing or ambiguous no-op configuration before `modal.App`, Volume
access, or image creation.

### Important correction: the clean baseline runner was not the working runner

`modal-comfyui/h3_ref2va_baseline.py` was attempted on the Chris Evans 720p
case, but it did not produce a result. It passed the graph/schema preflight,
loaded the checkpoint and VAEs, accepted the prompt, and then the ComfyUI
process aborted at first denoise with native
`c10::AcceleratorError: CUDA error: invalid argument` from
`CUDAMallocAsyncAllocator.cpp:206`. The client then saw a connection reset.
The diagnostic retry reproduced the same class of failure. There is no
completed history or MP4 from those attempts. Therefore this file was
removed. It must not be recreated or used as a production inference
entrypoint.

The historical outputs that actually completed were produced by the already-
working `modal-comfyui/h3_score_bias_check.py` transport, invoked by
`scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py`,
`scripts/run_ref2va_two_long_discord_baselines_20261215.py`, and earlier
selection scripts. Those controllers injected `score_bias_identity.py`; the
identity function returned stock attention unchanged, and the prompt-file path
recorded `bias=0.0`, `time_scale=0.0`, and `score_bias_enabled=false`. That is
baseline behavior by the saved manifest, and it is how the documented recent
baseline outputs were actually run. It is not a clean baseline-only transport:
the old controller still imports the score-bias seam. Keep that distinction
explicit. The old path is historical provenance, not permission to reopen the
rejected score-bias branch.

### Retired clean runner record — do not use

The deleted file was:

`modal-comfyui/h3_ref2va_baseline.py`

It imports the code-defined `image` from `modal-comfyui/comfyui.py` and
contains no score-bias module. Its `validate_baseline()` function rejects
score-bias, LoRA, adapter, `GetVideoComponents`, `VHS_LoadVideoFFmpeg`, and
`VHS_LoadVideoPath` references. It also verifies the fixed checkpoint, VAEs,
sampler, seed, coupling values, audio lock, and the three direct
`VHS_LoadVideo.IMAGE` connections before Modal submission.

Its historical render lifecycle was deliberately explicit, but the file is
deleted. The details below are retained only as failure provenance; do not
follow its invocation or recreate it:

1. Refuse a non-empty run directory; never reuse stale history or output.
2. Rewrite only the graph's source/audio fields to the staged basenames.
3. Hash source, WAV, and graph into `input_hashes.json` and write
   `baseline_manifest.json` before submission.
4. Apply the two pinned v0.39.0 runtime overlays: H3 row-mask metadata
   compatibility and the packed-value lifetime fix. These are compatibility
   fixes, not a score-bias or quality experiment.
5. Verify the populated model volume and LipForcing assets, start the private
   ComfyUI server on `127.0.0.1:8188`, and save `/system_stats`, an empty
   pre-submit `/queue`, and live `/object_info` schemas.
6. Upload only the flat source/WAV basenames, submit `/prompt`, poll the
   completed `/history/<prompt_id>`, and download the SaveVideo result in
   512-KiB parts.
7. Reassemble `output.mp4`, run `ffprobe`, and finish the manifest with the
   prompt id, output path, and completed status.

The old default invocation from `modal-comfyui/` is intentionally removed:

```text
cd /Users/yuvraj/Desktop/minimax_h3/modal-comfyui
COMFY_PROFILES=h3 \
COMFY_VER=v0.39.0 \
MODAL_PIN_COMFY_TORCH=true \
MODAL_DOWNLOAD_MODELS=false \
MODAL_SKIP_BANDIT=true \
MODAL_GPU=RTX-PRO-6000 \
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync \
<removed — this command must fail because the runner no longer exists>
```

The old file had a fixed Chris Evans default and did not forward arbitrary
graph/source/audio flags. Use the checked-in historical no-op schedulers for
approved baseline behavior; do not invoke `h3_score_bias_check.py` directly.

The old runner created `/tmp/h3_ref2va_baseline` with `exist_ok=False`. Its
known first-denoise CUDA abort is an execution failure, not a lipsync result.
There is no supported retry path for that deleted file.

### Rebuilding the Modal profile and H3 volume

The weight/bootstrap script used for the current Ref2VA Modal profile is:

`modal-comfyui/scripts/populate_ref2va_volume.py`

It is separate from the image and inference runner. It mounts the persistent
Volume `hf-hub-cache-ref2va-lipsync`, uses the Modal secret named
`huggingface-secret`, and calls Hugging Face `snapshot_download` for exactly
these required Ref2VA files:

```text
Comfy-Org/MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
Comfy-Org/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
Comfy-Org/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors
Comfy-Org/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors
```

It then stages the fixed LipForcing mask (`mask(1).png`) and InsightFace
detector files (`det_10g.onnx`, `2d106det.onnx`), downloads the H3 workflow
guide files, writes `/cache/h3_ref2va_model_manifest.json`, creates the model
symlinks, and commits the Volume. It does not install ComfyUI or run
inference.

The code-defined image/runtime setup is a different file:

`modal-comfyui/comfyui.py`

With `COMFY_PROFILES=h3`, it builds the Python 3.12 Debian image, installs
ComfyUI `v0.39.0` with CUDA 13.0, pins the H3 Torch stack, installs the H3
profile custom nodes, copies the local LipSync Lab/Mask nodes and exact-audio-
lock compatibility file, and checks out LipForcing at commit
`fc864771eb347ca3ccaaef9c0b583ff6ccc9f184`. With
`MODAL_DOWNLOAD_MODELS=false`, it links the already-populated Volume rather
than downloading weights during image construction.

The clean setup sequence, only when the target Modal profile/Volume must be
rebuilt, is:

```text
cd /Users/yuvraj/Desktop/minimax_h3/modal-comfyui
uv sync

# Authenticate the intended Modal account first and ensure its
# `huggingface-secret` exists. This populates the persistent H3 Volume.
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync \
uv run modal run scripts/populate_ref2va_volume.py

# Do not run the deleted clean runner. Use one of the checked-in no-op
# baseline schedulers documented in Section 14 instead.
```

The `populate_ref2va_volume.py` command is the weight setup; the
`comfyui.py` image definition is the dependency/custom-node setup; and the
checked-in historical no-op schedulers are the only supported inference
entrypoints. `h3_ref2va_baseline.py` was deleted after its first-denoise
failure. The controller now hard-fails unless the no-op identity contract is
explicitly enabled.

After a Volume bootstrap, verify the manifest before any inference. The
bootstrap is complete only when the remote Volume contains
`/cache/h3_ref2va_model_manifest.json` and the four model families listed
above, plus the LipForcing mask and InsightFace detector files. The bootstrap
script does not install ComfyUI, custom nodes, or run a graph; those come from
the code-defined `comfyui.py` image. Normal inference must set
`MODAL_DOWNLOAD_MODELS=false` so it reuses the Volume instead of downloading
weights again.

One reproducibility caveat is recorded here because it affects future image
rebuilds: the current H3 `plugins.py` entry for VideoHelperSuite has a
repository URL but is not commit-pinned in the Modal profile. The direct-VHS
Colab setup uses revision `775ae691ecbab6a6d09a2c186f95d130cf8a10d3`; that
pin must not be claimed for a newly rebuilt Modal image unless the live image
or profile source proves it. Reuse the already-tested image/Volume and verify
the live VHS schema before a future render.

One additional hard rule is deliberate: do not invoke the underlying
`h3_score_bias_check.py` controller directly. It now requires
`H3_SCORE_BIAS_NOOP_BASELINE=1`,
`H3_SCORE_BIAS_NOOP_RUNNER=historical_noop_scheduler_v1`, the approved
identity implementation, an existing prompt file, and
`H3_SCORE_BIAS_ARMS=baseline_target`; otherwise it fails before Modal image
creation. This prevents an active score-bias run from being mistaken for
baseline and prevents an accidental image build from an incomplete command.

## 4. Modal environment that produced the usable results

Use the code-defined image object in:

`modal-comfyui/comfyui.py`

The validated runtime contract is:

```text
Modal Volume: hf-hub-cache-ref2va-lipsync
GPU: RTX-PRO-6000
ComfyUI: v0.39.0
Torch: 2.10.0+cu130
Python: 3.12.x (verify live patch version)
COMFY_PROFILES=h3
dense/default PyTorch attention
```

The image is built from Python 3.12 with CUDA 13.0 and the pinned H3 stack
(Torch 2.10.x, torchao 0.16.x, torchvision 0.25.x, torchaudio 2.10.x,
torchcodec 0.10.x, CuPy CUDA 13.x). The H3 weights and LipForcing assets are
already on the volume. Do not make a new image, use a generic latest image,
change CUDA/GPU, install another ComfyUI, move the VAE to CPU, use low-VRAM
mode, or invent a restart path.

Before a future authorized render, verify live `/system_stats`, `/queue`, and
`/object_info`, including `VHS_LoadVideo`, `LipForcingMask`,
`MiniMaxH3ExactAudioLock`, and `MiniMaxH3AudioReferenceCoupling`. If the live
runtime does not match, stop before inference.

## 5. Input-video catalogue

These are the source cases actually used in the current Ref2VA comparison
work. Dated run packages contain the exact normalized copies and hashes.

| Source case | H3-ready source contract | Main uses |
|---|---:|---|
| Titanic Leo / Titanic acceptance gate | 576x576, 24 fps, 107-frame short contract | original Tom Cruise gate; singing/rap and Ref2VA/FL2VA audits |
| Tom Holland close-up | 576x320, 24 fps, 107 frames | Chris Evans/Tom Cruise and singing/rap baselines; 704/768 matrix; long loop smoke |
| Chris Hemsworth portrait | 448x864, 24 fps, 107 frames | DemoDay15, Chris Evans, Tom Cruise, and Rap God cases; score-bias historical audit |
| RDJ Iron Man quote | native 1920x1080 source; 24-fps 107-frame and 29.97-fps 5.679-s catalog copies | cleaned Despacito and Rap God resolution tests |
| Chris Evans portrait 720 | 720x1280 source copy, normalized to 24 fps/107 frames | cleaned Despacito baseline at 704x1280; historical Rap God high/low artifacts |
| Chris Evans portrait 1080 | 1080x1920 source copy, normalized to 24 fps/107 frames | cleaned Despacito baseline at 1088x1920; historical Rap God high artifact |
| Habits that make you attractive | original 1280x720, first 30 s normalized to 720 frames | 576x320 Discord 30-s baseline |
| LET THEM — JUST LET THEM | 1080p first 4.45 s and 360p first 30 s | 1504x1088 cleaned Despacito baseline and 640x352 Discord baseline |
| What makes people attractive | 1080p first 4.45 s and 360p first 30 s | 1504x1088, 1248x704, and 640x352 Discord baselines |
| How to make mean women TIP TOE around you | 1080p first 4.45 s | 1504x1088 and 1248x704 cleaned Despacito baselines |

The original Chris Evans files are:

```text
/Users/yuvraj/Downloads/chris_evans_720p_trimmed.mp4
/Users/yuvraj/Downloads/chris_evans_1080p_trimmed.mp4
```

The preserved H3-ready copies are:

```text
runs/ref2va_vhs_chris_evans_native_20261214/inputs/chris_evans_720p_4p45_24fps.mp4
runs/ref2va_vhs_chris_evans_native_20261214/inputs/chris_evans_1080p_4p45_24fps.mp4
```

Do not replace those with the unrelated `chris_evans_720p.mp4` or
`chris_evans_1080p.mp4` files without recording a new source hash and
contract.

## 6. Audio catalogue and cleaning status

### Short controlled music/rap inputs

The original source catalogue is
`runs/ref2va_singing_audio_source_catalog_20261213/README.md`. The files
included:

| Audio | Original duration/use | H3 handling |
|---|---:|---|
| `lipsync/song_audios/dspacito.wav` | 10.000 s, singing/music | first 4.45 s fitted for short runs; MelBand-cleaned from the requested 3-s offset for the later cleaned cases |
| `lipsync/song_audios/output (8)_extracted.wav` | 5.178 s, singing/music | first 4.45 s fitted for the Tom/Leo stress cases |
| `lipsync/song_audios/umbrella_00m20_00m25.wav` | 5.000 s excerpt | first 4.45 s fitted for the Tom stress case |
| `lipsync/song_audios/rap_goddd.mp3` | 4.041 s, rapid rap | used with trailing silence under the 4.45-s H3 contract |
| `lipsync/14s_love2.mp3` | 14.445688 s | fitted derivative used for the historical planned/selection case; not a verified MelBand-cleaned file |

The relevant cleaned short files are:

```text
runs/ref2va_melband_clean_rap_god_20261213/rap_god_vocals_32k_mono.wav
runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav
runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav
```

The cleaned Rap God and Despacito fitted derivatives used in the later
resolution runs were verified by decoding the output MP4 audio back to mono
32 kHz. Zero-lag correlations were `0.9999324` for Rap God and `0.9997468`
for Despacito; the small difference is AAC encoding.

MelBandRoFormer is a separate audio-only preprocessing step. It is not a
node in the H3 graph. The clearest observed benefit was Tom Holland + cleaned
Rap God, where closures and aperture transitions were cleaner than the raw
audio case. Hemsworth + cleaned DemoDay15 was approximately a visual tie.
Do not generalize this to every audio.

### Long cleaned speech files

The 20-second-plus MelBand batch is recorded in
`runs/melband_long_audio_clean_20261214/README.md`:

| Cleaned H3-ready WAV | Duration | Inference status |
|---|---:|---|
| `man_speak_24p88/man_speak_24p88_vocals_32k_mono.wav` | 24.880 s | cleaned only; no production inference |
| `man_speak_25p85/man_speak_25p85_vocals_32k_mono.wav` | 25.853875 s | cleaned only; no production inference |
| `man_speak_30s/man_speak_first30s_vocals_32k_mono.wav` | 30.000 s | cleaned only; no production inference |
| `auk_en_d_23p88/en_d_vocals_32k_mono.wav` | 23.880 s | cleaned only; no production inference |
| `auk_en_1_28s/en_1_vocals_32k_mono.wav` | 28.000 s | cleaned only; no production inference |

The long Tom Holland loop smoke used a separate 26.75-second derivative of
`man_speak` and produced a 26.416688-second 480x320 output. That smoke used
the historical score-bias-enabled transport and is therefore an execution
smoke, not baseline evidence or a production-quality claim.

The raw `/Users/yuvraj/Downloads/discord_voice.mp3` is about 53.21 seconds.
The completed 30-second Discord runs used its first 30 seconds converted to
PCM16 mono 32 kHz. They were target-only baseline runs; no MelBand cleaning
was applied to those Discord cases.

## 7. Completed result ledger

All paths below are workspace paths. Every listed result has a downloaded MP4
and completed history unless explicitly marked historical or incomplete.

### A. Certified baseline behavior

| Case | Canvas / duration | Output | Assessment / status |
|---|---:|---|---|
| Chris Evans + cleaned Despacito, 720 source | 704x1280, 4.458333 s | `runs/ref2va_vhs_chris_evans_identity_baseline_despacito_720_20261214/score_bias/baseline_target.mp4` | native baseline behavior by no-op manifest; historical transport provenance; clearer aperture/event response than the 1088x1920 case |
| Chris Evans + cleaned Despacito, 1080 source | 1088x1920, 4.458333 s | `runs/ref2va_vhs_chris_evans_identity_baseline_despacito_1080_20261214/score_bias/baseline_target.mp4` | native baseline behavior by no-op manifest; historical transport provenance; sharper but less consistently responsive mouth timing than 704x1280 |
| RDJ + cleaned Despacito | 960x544, 4.458333 s | `runs/ref2va_resolution_rdj_halfres_20261214/deployed_existing_function/target.mp4` | accepted native baseline behavior; operator preferred it over problematic higher-resolution Despacito |
| RDJ + cleaned Rap God | 960x544, 4.458333 s | `runs/ref2va_resolution_rdj_halfres_rapgod_20261214/deployed_existing_function/target.mp4` | accepted native baseline behavior; cleaned audio proven by output-audio correlation; plausible event response, not a phoneme score |
| Tom + Rap God / Despacito; Leo + Rap God / Despacito | 704 and 768 classes, 4.458333 s | `runs/ref2va_resolution_tom_leo_704_768_cleaned_20261214/` | historical score-bias artifacts; manifests show `score_bias_enabled=true`, so they are not baseline evidence |
| LET THEM + cleaned Despacito | 1504x1088, 4.458333 s | `runs/ref2va_vhs_let_them_despacito_baseline_1504x1088_20261215/score_bias/baseline_target.mp4` | native baseline behavior by no-op manifest; historical transport provenance; direct VHS canvas test; 16:9 source center-fit into narrower canvas, so horizontal edge content is removed |
| What Makes People Attractive + cleaned Despacito | 1504x1088 and 1248x704, 4.458333 s | `runs/ref2va_vhs_what_makes_people_attractive_despacito_baseline_*_20261215/` | both native baseline-behavior target renders by no-op manifest; historical transport provenance; 1248x704 is the practical lower canvas; do not claim a universal resolution winner from this pair |
| TIP TOE + cleaned Despacito | 1504x1088 and 1248x704, 4.458333 s | `runs/ref2va_vhs_mean_women_tip_toe_despacito_baseline_*_20261215/` | both native baseline-behavior target renders by no-op manifest; historical transport provenance; same canvas caveat as above |
| Habits + Discord first 30 s | 576x320, 29.958344 s | `runs/ref2va_vhs_habits_attractive_discord_baseline_576x320_30s_20261214/score_bias/baseline_target.mp4` | native baseline behavior by no-op manifest; historical transport provenance; output has audio and completed long-duration execution |
| LET THEM + Discord first 30 s | 640x352, 29.958344 s | `runs/ref2va_vhs_let_them_discord_baseline_640x352_30s_20261215/score_bias/baseline_target.mp4` | native baseline behavior by no-op manifest; historical transport provenance; 640x352 is the 32-aligned near-native canvas |
| What Makes People Attractive + Discord first 30 s | 640x352, 29.958344 s | `runs/ref2va_vhs_what_makes_people_attractive_discord_baseline_640x352_30s_20261215/score_bias/baseline_target.mp4` | native baseline behavior by no-op manifest; historical transport provenance; same contract as LET THEM |
| Tom Holland singing/rap set | 576x320, 4.458333 s | `runs/ref2va_tom_holland_singing_baseline_20261213/` and its fitted/transport2 children | target and neutral characterization set completed; Output (8), Umbrella, Despacito, and Rap God; neutral is historical diagnostic evidence, not a future routine requirement |

The `score_bias` directory name in the certified rows is retained in the
historical run package only. The corresponding manifest is what proves that
the identity transport left native attention unchanged. Future output paths
must avoid that naming ambiguity.

For the specific “how many 1080-class cases were actually tried?” question,
excluding RDJ there are five relevant high-canvas outputs in the current
inventory: Chris Evans + cleaned Despacito at 1088x1920, Chris Evans + Rap God
at 1088x1920, LET THEM + cleaned Despacito at 1504x1088, What Makes People
Attractive + cleaned Despacito at 1504x1088, and TIP TOE + cleaned Despacito
at 1504x1088. Only the first, third, fourth, and fifth are certified baseline
artifacts in this ledger; the Chris Evans Rap God high-canvas output is a
historical score-bias artifact. Their lower-canvas counterparts include Chris
Evans Despacito at 704x1280, What Makes and TIP TOE at 1248x704, the Tom/Leo
704/768 matrix, and historical score-bias RDJ/Chris Evans Rap God outputs.

### B. Historical score-bias or otherwise non-baseline artifacts

These files exist and may be useful for visual history, but they must not be
used as baseline evidence:

| Case | Provenance |
|---|---|
| RDJ 1248x704 Rap God and Despacito | `runs/ref2va_resolution_rdj_704short_rapgod_20261214/` and `runs/ref2va_resolution_rdj_despacito_704short_20261214/`; manifests show `score_bias_enabled=true`, `bias=2.0`, `time_scale=8.0` |
| RDJ 1920x1088 Rap God | `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/`; manifest shows score bias active |
| RDJ 1920x1072 Despacito site/new-account output | `runs/ref2va_new_modal_account_melband_rdj_despacito_from3s_20261213/`; despite the old `baseline_target` filename, its manifest shows score bias active; it is not a baseline result |
| Chris Evans 1088x1920 and 704x1280 Rap God | `runs/ref2va_vhs_chris_evans_native_1080p_retry2_20261214/` and `runs/ref2va_vhs_chris_evans_native_720p_20261214/`; historical score-bias path, not the cleaned Despacito baseline pair |
| Tom Holland loop6 + long `man_speak` | `runs/ref2va_vhs_tom_holland_loop6_20261214/`; manifest shows score bias active; output proves a long run completed, not baseline quality |
| 12/13 new-Modal-account MelBand outputs labelled `baseline_target` | `runs/ref2va_new_modal_account_melband_*_20261213/` and `runs/ref2va_new_modal_account_baseline_hemsworth_rap_god_20261213/`; their manifests show `score_bias_enabled=true`; keep them as historical visual outputs, not baseline evidence |

The older problematic RDJ high-resolution Despacito output was therefore not
evidence of a clean baseline failure. It was a high-resolution historical
score-bias artifact. The later 1920x1088 RDJ outputs in Section 14 are a
separate no-op baseline batch and must be classified from their own manifests.

### B.1 Resolution and step provenance matrix

This matrix is provenance only. It deliberately records filenames, canvas,
steps, and manifest classification without adding a new visual verdict.

| Output file | Canvas | Steps | Classification from saved manifest |
|---|---:|---:|---|
| `runs/ref2va_resolution_rdj_halfres_20261214/deployed_existing_function/target.mp4` | 960x544 | 25 | baseline behavior; `bias=0`, `time_scale=0`, `score_bias_enabled=false`, `score_bias_noop.py` |
| `runs/ref2va_resolution_rdj_halfres_rapgod_20261214/deployed_existing_function/target.mp4` | 960x544 | 25 | baseline behavior; `bias=0`, `time_scale=0`, `score_bias_enabled=false`, `score_bias_noop.py` |
| `runs/ref2va_vhs_chris_evans_identity_baseline_despacito_720_20261214/score_bias/baseline_target.mp4` | 704x1280 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_vhs_chris_evans_identity_baseline_despacito_1080_20261214/score_bias/baseline_target.mp4` | 1088x1920 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_vhs_what_makes_people_attractive_despacito_baseline_1248x704_20261215/score_bias/baseline_target.mp4` | 1248x704 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_vhs_what_makes_people_attractive_despacito_baseline_1504x1088_20261215/score_bias/baseline_target.mp4` | 1504x1088 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_vhs_mean_women_tip_toe_despacito_baseline_1248x704_20261215/score_bias/baseline_target.mp4` | 1248x704 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_vhs_mean_women_tip_toe_despacito_baseline_1504x1088_20261215/score_bias/baseline_target.mp4` | 1504x1088 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_vhs_let_them_despacito_baseline_1504x1088_20261215/score_bias/baseline_target.mp4` | 1504x1088 | 25 | baseline behavior; identity no-op, `score_bias_enabled=false` |
| `runs/ref2va_rdj_full_1920x1088_rapgod_noop_baseline_20261215/score_bias/baseline_target.mp4` | 1920x1088 | 25 | baseline behavior; historical no-op scheduler, `score_bias_enabled=false` |
| `runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_20261215/score_bias/baseline_target.mp4` | 1920x1088 | 25 | baseline behavior; historical no-op scheduler, `score_bias_enabled=false` |
| `runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_30steps_retry_20261215/score_bias/baseline_target.mp4` | 1920x1088 | 30 | baseline behavior; historical no-op scheduler, `score_bias_enabled=false` |
| `runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_35steps_retry_20261215/score_bias/baseline_target.mp4` | 1920x1088 | 35 | baseline behavior; historical no-op scheduler, `score_bias_enabled=false` |
| `runs/ref2va_resolution_rdj_704short_rapgod_20261214/deployed_existing_function/target.mp4` | 1248x704 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_resolution_rdj_despacito_704short_20261214/deployed_existing_function/target.mp4` | 1248x704 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_resolution_tom_holland_704_despacito_20261214/score_bias/target.mp4` | 1248x704 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_resolution_tom_holland_704_rapgod_20261214/score_bias/target.mp4` | 1248x704 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_resolution_leo_704_despacito_20261214/score_bias/target.mp4` | 704x704 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_resolution_leo_704_rapgod_20261214/score_bias/target.mp4` | 704x704 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/score_bias/target.mp4` | 1920x1088 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true` |
| `runs/ref2va_score_bias_selection_20261213_rdj_despacito_23step_rdj_despacito/score_bias/baseline_target.mp4` | 1920x1072 | 23 | score-bias selection artifact; `score_bias_enabled=true`, both baseline and score-bias arms were present |
| `runs/ref2va_vhs_rdj_despacito_960x544_20261214/score_bias/target.mp4` | 960x544 | 25 | score-bias artifact; `bias=2`, `time_scale=8`, `score_bias_enabled=true`; do not confuse with the no-op RDJ 960x544 file above |

No completed H3 graph or manifest in the workspace records a 38-step run. The
step values found in the relevant Ref2VA graphs are 23, 25, 30, and 35.

### C. Failed or incomplete items

- The Cloudflare Chris Evans Despacito attempts returned 502s; the second
  server recorded a native `SIGABRT`/CUDA invalid-argument failure before
  completed history. No quality result exists for those attempts.
- The old native RDJ 960x544 selection attempt timed out before output; do not
  use its queued prompt as evidence.
- The 288x160 Tom direct-VHS smoke failed at LipForcing face detection before
  denoising. It is not a lipsync-quality result.
- The native-attention measurement attempts lost the worker and produced no
  completed trace or video. They do not justify a score-bias parameter.

## 8. Resolution findings

### What changed internally

Changing the target canvas changes the latent spatial grid and the number of
target-video H3 rows while the audio clock remains fixed. For the RDJ audit,
the target-video rows were approximately:

| Canvas | Target-video rows | Full packed sequence |
|---|---:|---:|
| 1248x704 | 27,456 | 62,281 |
| 1376x768 | 33,024 | 67,849 |
| 1920x1088 | 65,280 | 100,105 |

The target audio remains 356 packed rows and the guide audio remains 320
rows. At 1088 versus 704, target-video rows grow about 2.38x, the full packed
sequence about 1.61x, and the rough quadratic score-work proxy about 2.58x.
These are architectural facts, not a lipsync metric. The available traces do
not identify whether high resolution causes weaker audio-key selection,
later-block overwrite, reference competition, or simply a less favorable
learned operating regime.

### Loader and crop rule

Official ComfyUI `LoadVideo` has no width/height controls. The external
VideoHelperSuite `VHS_LoadVideo` node does. The canonical direct-VHS graph
uses normal `VHS_LoadVideo` at pinned upstream revision
`775ae691ecbab6a6d09a2c186f95d130cf8a10d3`, with both dimensions explicit and
32-aligned. It center-fits when the requested aspect differs from the source.

Measured source-content changes were small and horizontal:

- Tom `576x320 -> 1248x704`: 4 source pixels removed per side, no vertical
  crop;
- RDJ `1920x1080 -> 960x544`: 7 source pixels removed per side, no vertical
  crop.

This is why direct VHS is the preferred operational target-canvas workflow,
not because it changes the learned lipsync behavior. Do not claim exact
aspect-ratio preservation or a phoneme improvement from the loader alone.

The older RDJ ImageScale source-fit graph is a separate valid path. It uses
`ImageScale(crop="disabled")` before source-preservation VAE encoding, keeps
native face alignment and native reference inputs, and uses 960x544. It
preserves the full frame but stretches the height by about 0.74% because
exact half-height 540 is not 32-aligned. Do not transfer that no-crop claim
to direct VHS.

### Practical resolution conclusion

The evidence supports a practical quality-envelope rule, not a universal
resolution ban:

- use 704/768-class canvases when lipsync reliability is the priority;
- use 960x544 for the proven RDJ lower-resolution case;
- treat 1080-class output as case-dependent and not the production default;
- do not start another resolution/loader sweep to search for a fix;
- a new 1080 test is only a user-authorized render for a specific source/audio
  case; ordinary output uses the fixed selected Score Bias 2 lane, while a
  baseline control must be explicitly requested and separately manifested.

## 9. Longer-than-15-second behavior

The longer outputs are still H3 video generation. They are not silent source
videos with audio muxed after the fact. Ref2VA takes a video reference and a
source-preservation latent/mask, then runs the H3 denoising trajectory over
the supplied temporal latent contract. The reference/masked-source setup is
why this workflow can execute beyond the short 15-second regimes associated
with other H3 generation endpoints. It does not prove unlimited duration or
long-form quality.

The completed 30-second direct-VHS outputs are about 29.958 seconds because
the 720-frame/24-fps decode is represented as 719 encoded frames in the final
container. The Tom loop smoke decoded to 26.416688 seconds from a requested
26.75-second H3 timeline. Review long outputs after 15 seconds at normal
speed; do not infer a duration guarantee from successful execution alone.

## 10. Known mistakes and prevention rules

These are the errors that must not recur:

| Mistake | Corrective rule |
|---|---|
| Generic/latest Modal image or mismatched CUDA/Torch | reuse `modal-comfyui/comfyui.py`, the H3 volume, RTX-PRO-6000, ComfyUI 0.39.0, Torch cu130 |
| Treating `score_bias/` path as proof of bias or no bias | inspect `bias_config.json`; future runs must use the explicit selected or baseline-control runner and unambiguous output path |
| Reusing the old score-bias runner for a new “disabled” baseline | stop if a baseline-only transport is unavailable |
| Supplying Mac paths to remote ComfyUI | stage flat basenames in the remote input directory and verify `/object_info`/history inputs |
| Wrong VHS output type wired to `GetVideoComponents` | wire `VHS_LoadVideo.IMAGE` directly to reference, mask, and source-VAE image inputs |
| Using VHS embedded audio | keep it disconnected; use fitted external WAV through Exact Audio Lock |
| Wrong LipForcing output connected to `MASK` | use the actual `MASK` output, output 1, and validate the graph before queueing |
| Audio longer than the H3 timeline | trim tail or pad trailing silence after resampling; never stretch or loop for the 4.45-s contract |
| RDJ graph canvas changed but preservation latent left native | change the whole intended canvas path together, or use the documented direct-VHS graph |
| Assuming high-resolution execution failure proves a hard model limit | compare completed histories and outputs; current evidence shows a quality envelope, not a single bug |
| Using a 288x160 face-detection smoke as quality evidence | keep face detection on a sufficiently resolved source/canvas; record detector failure separately |
| Claiming a transcript timing problem | the timestamped transcript was correct; the prompt branch failed on output quality |
| Spending time on color transfer while evaluating lipsync | keep the darker-face/color issue out of scope unless explicitly reopened |
| Treating queued prompts, app ids, or output filenames as results | require completed history, downloaded MP4, `ffprobe`, and saved provenance |

## 11. Fresh-agent continuation contract

For a documentation or analysis request, remain read-only and use this file
plus the linked run READMEs. For a future explicitly authorized target
render:

1. Read `AGENTS.md`,
   `ComfyUI-H3-LipSync-Lab/AGENTS.md`,
   `docs/REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md`,
   `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`,
   `docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`, and the relevant run
   README.
2. State the exact source, exact audio, effective duration, canvas, and one
   target-only selected-lane operation before running. If a baseline control
   is requested, say so explicitly.
3. Verify the live Modal or Colab runtime and schemas. Do not create a new
   runtime, image, CUDA profile, or dependency stack.
4. Use direct `VHS_LoadVideo` with explicit 32-aligned dimensions, external
   exact WAV, fixed native settings, and the selected Score Bias 2 plus
   AlignRestore runner. Use the baseline runner only for an explicit control.
5. Save the graph, input/audio hashes, schema/system/queue evidence, prompt
   id, completed history, output, `ffprobe`, and a concise visual verdict.
6. Do not add a neutral control unless the request makes a causal claim or
   explicitly asks for one.
7. Do not reopen score-bias amplitude/time-scale sweeps, timestamped prompts,
   resolution sweeps, color correction, generic backend swaps, LoRA, VAE
   changes, mask geometry, or strength/routing/gate schedules for current
   weights. The fixed selected Score Bias 2 lane is already the ordinary
   output policy.

The only defensible route to a material lipsync improvement beyond the
selected lane is a new learned conditioning objective, a matching trained
audio adapter/checkpoint, or a genuinely new model path. Existing
current-weight heuristic sweeps are closed.

## 12. Output proof and comparison procedure

This is the required analysis path for future completed outputs. It separates
“the job ran” from “the output is better.”

### 12.1 Prove the run before reviewing quality

For each run, check all of the following in the same dated run root:

1. `bias_config.json` or the new baseline manifest proves the actual attention
   operation. A `score_bias/` directory name, a prompt id, or an output
   filename is not enough.
2. `history.json`/the saved history response contains the submitted prompt id
   with completed/success status.
3. The downloaded MP4 is non-empty and its hash is recorded. A queued prompt
   or a worker/app id is not output evidence.
4. `output_ffprobe.json` records the actual video dimensions, frame rate,
   frame count, duration, and audio stream. Confirm that the output audio is
   present and has the expected sample rate/channels.
5. `graph_api.json`, the prompt, source/audio hashes, live schema/system
   evidence, and the exact fitted WAV are present. If any of these are absent,
   classify the item as incomplete provenance rather than a quality result.

For the historical no-op baseline artifacts, the decisive manifest check is:

```bash
jq '{bias,time_scale,score_bias_enabled,implementation,arms}' \
  <run-root>/score_bias/bias_config.json
```

The acceptable historical result is `bias=0.0`, `time_scale=0.0`,
`score_bias_enabled=false`, `arms=["baseline_target"]`, and
`implementation=.../score_bias_identity.py`, together with completed history
and a downloaded MP4. Label that result “native baseline behavior — historical
no-op transport,” never “clean baseline-only runner.”

### 12.2 Audio and event alignment

Use the exact WAV staged into the graph, not an original file with a similar
name. It must be PCM16, mono, 32 kHz. Run:

```bash
python scripts/render_h3_audio_event_sheets.py \
  <source.mp4> <target.mp4> <neutral.mp4> <exact_fitted.wav> \
  <run-root>/event_review \
  --mouth-crop <WxH+X+Y>
```

The renderer uses 20-ms RMS windows with a 10-ms hop, selects five local
maxima separated by at least 0.35 s, records the supporting onset threshold
`max(max_rms*0.12, 0.002)`, maps event time with `round(time*24)`, and writes
the event frame plus/minus four frames. RMS peaks are energy events, not
phoneme, syllable, word, or correctness labels.

These two metric scripts were written around the standard short 107-frame
contract: the event-sheet renderer clamps its extraction window to the first
107 frames, and the regional metric script analyzes at most 96 H3 frames. Do
not present them as a complete 30-second analysis. For 30-second outputs,
review the entire file at normal speed and inspect the post-15-second region;
only use a longer-window metric after explicitly adapting and checking the
frame bounds and face geometry.

Use a geometry-appropriate mouth crop for each source. The Titanic default
crop in the script is not universal; do not reuse it for portrait, RDJ, or
other face locations without checking the actual frame. Inspect the entire
video at normal speed, then inspect every event window for aperture, lip
separation, mouth corners, jaw movement, teeth/tongue/dark-mouth texture, and
closure timing. Also inspect identity, eyes, pose, framing, lighting,
background, beard/cheeks/skin, and late-video stability. For a long output,
inspect the region after 15 seconds separately; successful decoding is not a
long-duration quality proof.

### 12.3 Regional metrics

For a target/source/neutral engineering comparison, run:

```bash
python scripts/compare_h3_audio_events.py \
  <source.mp4> <target.mp4> <neutral.mp4> <exact_fitted.wav> \
  <run-root>/event_metrics \
  --mouth-region <x,y,w,h> \
  --upper-face-region <x,y,w,h> \
  --background-region <x,y,w,h>
```

The script reports per-frame regional MAE and event/off-event summaries for
the mouth, upper face, and background. The documented default Titanic regions
are mouth `(260,320,100,70)`, upper face `(245,235,130,70)`, and background
`(20,20,100,100)`; use and record different regions when the face/canvas
changes. Require target-source change, target-neutral separation,
event-localized timing, and stable upper-face/background behavior together.
Do not call whole-video MAE, mouth MAE, or RMS a phoneme/lipsync score. These
numbers measure localized image change and audio dependence only.

The historical baseline-versus-score-bias comparison script is retained only
as archival provenance. Do not run it for a new comparison, resolution
decision, lipsync assessment, or production selection. Use only the verified
baseline paths in Section 7 and the manifest gate above.

### 12.4 Side-by-side review rules

Create labelled comparisons only after provenance and event sheets are saved.
Use labels that state the actual role: `source/reference`, `H3 baseline
target`, `historical score-bias target`, `Sync2 output`, or `cleaned-audio
H3 target`. Do not label a `score_bias/` path “baseline” without its manifest
classification. Compare outputs at the same canvas for pixel metrics; across
different resolutions, use side-by-side visual review and do not compare raw
pixel MAE as if it were a quality score.

The final verdict must say separately: audio was present and matched; mouth
motion followed the high/low-energy regions plausibly; opening and closing
were timed plausibly; the output preserved the source; and whether any change
was generic motion, crop/geometry error, texture damage, or a real
event-localized improvement. Never promote an output because it merely has
more visible mouth movement.

## 13. Optional Pika H3 Flex Ref2VA LoRA — pending test

This is a new, separately scoped candidate. It is not part of the accepted
baseline and has no completed local H3 render yet. The adapter has now been
staged in the existing Modal Volume; staging is not inference evidence.

```text
repository: Pika-Labs/Pika-H3-Flex
file: comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
revision: ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56
size observed from Hugging Face: 1,956,172,176 bytes
sha256: e4d058fbd027377b925a0ee607b514ddd9037873fee3afa05d73b302e6f7f8e1
ComfyUI target: models/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
```

The file is a native ComfyUI BF16 adapter identified by the publisher as the
matching Ref2VA LoRA. It is materially different from the previously rejected
4/8-step adapters, which were either the wrong family, mismatched to Ref2VA,
or degraded mouth/teeth texture. That makes this adapter worth one controlled
compatibility test, but not worth changing the production default before an
output proves it.

The adapter was staged separately with
`modal-comfyui/scripts/populate_pika_ref2va_lora.py` after the base Volume
bootstrap. The staging script updates the existing manifest, commits the same
`hf-hub-cache-ref2va-lipsync` Volume, and does not run inference. It is not
added to the default H3 profile or baseline graph, so ordinary baseline
renders do not load it.

Important sampling constraint: the publisher's ComfyUI guide specifies LoRA
strength `1.0` and a Pika H3 Flex six-NFE schedule with knots
`1000/750/500/250/100/40/0`, video shift `12`, and audio shift `3`. A blind
25-step insertion into the accepted baseline is not a valid Pika test. The
first authorized test must therefore be a separately labelled Ref2VA adapter
compatibility smoke at a 704/768-class canvas, using the matching Pika sampling
contract if the local ComfyUI graph exposes it. Keep source, exact WAV, seed,
VAE, mask, canvas, and review procedure fixed. Do not combine this first test
with 1080-class resolution.

The falsifiable prediction is: the matching Ref2VA adapter should produce
more event-localized mouth aperture/closure and less generic lower-face motion
than the corresponding unadapted Pika-compatible control, without damaging
identity, teeth/tongue/dark-mouth texture, beard/cheeks, eyes, framing,
background, or audio timing. Reject it if it only increases mouth movement,
damages texture/preservation, fails native graph compatibility, or gives no
repeatable event-localized improvement. Only after a clean lower-resolution
smoke succeeds is one source-specific 1080 comparison justified; the existing
1080 quality-envelope problem is not evidence that this LoRA fixes it.

## 14. Operator-authorized RDJ full-canvas baseline batch — 2026-12-15

This batch was explicitly authorized after the clean baseline runner failed at
the first denoise. It is not a score-bias experiment. It uses the already
working historical transport with the score-bias operation disabled:

```text
transport: modal-comfyui/h3_score_bias_check.py
implementation: modal-comfyui/score_bias_identity.py
score_bias_enabled: false
bias: 0.0
time_scale: 0.0
arms: baseline_target only
```

`score_bias_identity.apply()` returns `full` unchanged, and the baseline arm
sets `H3_SCORE_BIAS_ACTIVE=0`. The directory name `score_bias/` is therefore
transport provenance, not evidence that a score bias was active. These outputs
must be labelled **native baseline behavior — historical no-op transport**,
not “score-bias output” and not “clean baseline-only runner”.

The requested contract was held fixed across all cases: RDJ full source clip,
no 1.4-second trim, cleaned 32-kHz mono audio fitted to 4.45 seconds,
1920x1088 H3 canvas, direct VHS graph, official Ref2VA checkpoint, FP16 video
VAE, FP32 audio VAE, dense/default attention, seed 424242, simple scheduler,
`res_multistep`, exact audio lock, LipForcing mask, and the accepted coupling
settings. Only the audio case or step count changed.

The first scheduler was
`scripts/run_ref2va_rdj_full_1080_historical_noop_baselines_20261215.py`.
It invoked the two cases sequentially in this order:

1. Rap God, 25 steps:
   `runs/ref2va_rdj_full_1920x1088_rapgod_noop_baseline_20261215/score_bias/baseline_target.mp4`
2. Cleaned Despacito, 25 steps:
   `runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_20261215/score_bias/baseline_target.mp4`

The separate step-comparison scheduler was
`scripts/run_ref2va_rdj_despacito_30_35_historical_noop_20261215.py`.
Its first 30-step container exited with code 143 before history completion and
produced no MP4. That failed artifact is retained at
`runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_30steps_20261215/`.
There was no CUDA traceback, completed history, or quality result from that
attempt; it must not be counted as a failed model render.

The recovery scheduler,
`scripts/run_ref2va_rdj_despacito_30_35_historical_noop_retry_20261215.py`,
kept the same graph and transport, used fresh artifact roots, and explicitly
set `MODAL_MAXTIME=7200`, `MODAL_IDLETIME=300`, `MODAL_WAITTIME=60`, and
`MODAL_MAXSTARTTIME=900`. It then ran 30 steps followed automatically by 35
steps in one separate Modal app, sequentially:

3. Cleaned Despacito, 30 steps:
   `runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_30steps_retry_20261215/score_bias/baseline_target.mp4`
4. Cleaned Despacito, 35 steps:
   `runs/ref2va_rdj_full_1920x1088_despacito_noop_baseline_35steps_retry_20261215/score_bias/baseline_target.mp4`

Each completed run has a completed `baseline_target_history.json`, a
`run_manifest.json`, a saved `bias_config.json` proving the no-op settings,
and a downloaded MP4. `ffprobe` verified the same output contract for all four:

| case | video | audio |
|---|---|---|
| Rap God, 25 | H.264, 1920x1088, 24 fps, 107 frames, 4.458333 s | AAC, 32 kHz stereo, 4.450000 s |
| Despacito, 25 | H.264, 1920x1088, 24 fps, 107 frames, 4.458333 s | AAC, 32 kHz stereo, 4.450000 s |
| Despacito, 30 | H.264, 1920x1088, 24 fps, 107 frames, 4.458333 s | AAC, 32 kHz stereo, 4.450000 s |
| Despacito, 35 | H.264, 1920x1088, 24 fps, 107 frames, 4.458333 s | AAC, 32 kHz stereo, 4.450000 s |

The four files are also indexed without a visual verdict at
`runs/ref2va_rdj_full_1920x1088_noop_baseline_batch_20261215/README.md` with
machine-readable metadata in `manifest.json`. That index intentionally sets
`visual_analysis_saved=false`; it preserves the outputs and provenance only so
the operator can review them again independently.

This is an explicit operational exception to the normal score-bias lock,
authorized only because the clean runner was the failing path and the user
requested the proven historical runner with its operation disabled. Do not
turn this into a score-bias quality claim, do not enable the bias variables,
and do not replace the accepted 25-step baseline with the 30/35-step outputs
without visual review. For another run, use these exact scripts and settings
only when the operator explicitly requests this proven transport; otherwise
stop at preflight rather than silently inventing a new baseline runner.

## 2026-12-15 RDJ 1248x704 Despacito target-only baseline

Completed the requested 704-pixel-class RDJ target with
`scripts/run_ref2va_historical_noop_baseline.py` and the reviewed direct-VHS
graph. The successful retry is
`runs/ref2va_vhs_rdj_despacito_baseline_1248x704_retry_20261215/`. Its
manifest proves the exact cleaned Despacito WAV, `1248x704`, 25 steps,
`score_bias_enabled=false`, `bias=0.0`, `time_scale=0.0`,
`score_bias_identity.py`, and `baseline_target` only. Output ffprobe is
H.264 1248x704, 24 fps, 107 frames, 4.458333 seconds, with AAC 32-kHz
audio. The first attempt failed before inference on a remote/local import
guard mismatch; the compatibility fix was limited to running that
environment-dependent guard under `modal.is_local()` while retaining local
preparation validation.

The older 23-step artifact at
`runs/ref2va_score_bias_selection_20261213_rdj_despacito_23step_rdj_despacito/`
is not valid baseline-only comparison media: it records
`score_bias_enabled=true`, `bias=2.0`, `time_scale=8.0`,
the committed `score_bias.py` hook, and both baseline and score-bias arms. Exactly one
next test is authorized: matched event-frame review of this 1248x704 target
against the accepted 1920x1088 25-step baseline.
