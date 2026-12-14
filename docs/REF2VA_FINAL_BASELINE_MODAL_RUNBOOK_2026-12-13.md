# Final native Ref2VA baseline and Modal runbook — 2026-12-13

This is the canonical production baseline for current-weight MiniMax H3 Ref2VA
lipsync. It is target-only for routine output generation. The score-bias
selection branch is closed and must not be enabled for baseline renders.
The 2026-12-14 direct-VHS lower-resolution test is a separate, completed
workflow-path audit; it does not replace this native production baseline. Read
`REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md` before using that path.

## Canonical baseline

Use the dense native Ref2VA graph with the accepted mask-gated coupling:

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
LipForcing: enabled; latent mask applied to editable target-video rows
exact audio lock: enabled; overflow_policy=error
audio_strength: 0.05
reference_strength: 0.15
coupling blocks: 25..49
residual normalization: enabled
audio energy gate: enabled
reference routing: ref_img
reference subtraction steps: 0..100
audio routing: global
audio time window: 0
LoRA: none
acceleration adapter: none
```

The baseline must not contain a score/logit bias. When using the existing
runner, make this explicit with `score_bias_identity.py`; that helper returns
the stock attention result unchanged.

## Exact Modal image and runtime

There is no stable image tag to select. The working image is the local
code-defined object:

```text
/Users/yuvraj/Desktop/minimax_h3/modal-comfyui/comfyui.py: image
```

The runner imports it from:

```text
/Users/yuvraj/Desktop/minimax_h3/modal-comfyui/h3_score_bias_check.py
```

The image is built from `modal.Image.debian_slim(python_version="3.12")`,
installs Git/LFS, FFmpeg and the existing ComfyUI requirements, then installs
the H3 Torch stack from the CUDA 13.0 PyTorch index before ComfyUI:

```text
torch~=2.10.0
torchao~=0.16.0
torchvision~=0.25.0
torchaudio~=2.10.0
torchcodec~=0.10.0
cupy-cuda13x
```

ComfyUI is installed with `--nvidia --cuda-version 13.0
--skip-torch-or-directml --version v0.39.0`. Do not use the generic
`latest` recipe, a second ComfyUI installation, a different CUDA wheel
index, or a different GPU.

Use exactly this controller environment:

```text
COMFY_PROFILES=h3
COMFY_VER=v0.39.0
MODAL_PIN_COMFY_TORCH=true
MODAL_DOWNLOAD_MODELS=false
MODAL_SKIP_BANDIT=true
MODAL_GPU=RTX-PRO-6000
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync
```

The Modal function mounts the pre-populated Volume at `/cache`, runs the
private ComfyUI API at `127.0.0.1:8188`, and uses the RTX PRO 6000 Blackwell
Server Edition. Expected live values are:

```text
ComfyUI 0.39.0
Python 3.12.x (verify `/system_stats`; 3.12.6 was observed on 2026-12-14)
Torch 2.10.0+cu130
device cuda:0 NVIDIA RTX PRO 6000 Blackwell Server Edition
attention: pytorch/dense
```

Select the exact image by importing `comfyui.image`; do not pass a different
image object to `@app.function`.

## Exact baseline invocation

For a routine target-only baseline, stage one source video and one prepared
audio file in one flat input directory, then run:

```bash
ROOT=/Users/yuvraj/Desktop/minimax_h3
RUN="$ROOT/runs/ref2va_<case>"
INPUT="$ROOT/runs/<case_staging>/inputs"

H3_SCORE_BIAS_ARMS=target \
H3_SCORE_BIAS_RUN_DIR="$RUN" \
H3_SCORE_BIAS_INPUT_DIR="$INPUT" \
H3_SCORE_BIAS_TEMPLATE_GRAPH="$ROOT/runs/<matching_graph>/target/graph_api.json" \
H3_SCORE_BIAS_IMPLEMENTATION="$ROOT/modal-comfyui/score_bias_identity.py" \
H3_SCORE_BIAS_CASE=<case> \
H3_SCORE_BIAS_FILENAME_PREFIX=<case> \
COMFY_PROFILES=h3 \
COMFY_VER=v0.39.0 \
MODAL_PIN_COMFY_TORCH=true \
MODAL_DOWNLOAD_MODELS=false \
MODAL_SKIP_BANDIT=true \
MODAL_GPU=RTX-PRO-6000 \
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync \
uv run modal run "$ROOT/modal-comfyui/h3_score_bias_check.py"
```

If `H3_SCORE_BIAS_AUDIO_NAME` is used, its basename must exactly match the
staged file. Future baseline generation should use `H3_SCORE_BIAS_ARMS=target`
and the identity implementation; do not use the two-arm selection mode.

## Input contracts

The standard 107-frame, 24-fps H3 grid has 178 audio latent positions,
142,400 samples, or exactly 4.450000 seconds. The video container may report
4.458333 seconds; do not use that container duration for Exact Audio Lock.

Audio must be PCM16, mono, 32 kHz. For longer audio, create a deterministic
trimmed derivative. For shorter audio, preserve it and append trailing digital
silence only. Never stretch, loop, or silently replace the audio.

The prepared examples are under:

```text
runs/ref2va_score_bias_selection_inputs_20261213/inputs/audio_fit/
```

This is the historical 2026-12-13 RDJ selection contract. The RDJ source
remains native at 1920x1080/29.97 fps. Its requested output is
only a graph output setting of 960x544; never resize or re-encode the source.
Its 5.679002-second audio requires graph duration `5.679002`, producing an
H3-aligned 141-frame target. The corrected graph passed audio lock, but dense
960x544 inference timed out at step 4/25. Do not send this case through the
normal 900-second runner or substitute a smaller resolution and call it the
same test.

## Preflight proof required before sampling

The runner must save `stats.json`, `queue.json`, `schemas.json`,
`graph_api.json`, `bias_config.json`, and `hashes.json` before
`/prompt`. Verify:

1. `/system_stats` reports the pinned Torch/Python/GPU stack.
2. `/queue` has no running or pending job.
3. `/object_info` exposes every H3 node class in the graph.
4. The source and audio basenames exist in the staged input directory.
5. Output dimensions are divisible by 32; the source is not changed to satisfy
   output dimensions.
6. Baseline `bias_config.json` says `score_bias_enabled=false`,
   `bias=0.0`, and `time_scale=0.0`.
7. The graph contains `audio_routing=global`,
   `audio_time_window=0`, and `reference_routing=ref_img`.
8. Exact Audio Lock can contain the complete prepared WAV.

Only a completed `/history/<prompt_id>` with
`status.completed=true`, `status.status_str=success`, plus a downloaded MP4
is evidence. An app ID, queued prompt, local commit, or plausible graph is not
evidence.

## Errors already encountered — do not repeat

### Wrong source derivative

An early Hemsworth attempt used the wrong 576x320 derivative. It was aborted
before inference and has no quality result. Use the normalized
`448x864`, 24-fps, 107-frame portrait. Never substitute the raw 462x868
download or the 576x320 derivative.

### Generic/latest Modal image

The first temporary route used the generic/latest ComfyUI/Torch path instead
of the pinned H3 image recipe and was stopped before valid inference. Always
set `COMFY_VER`, `MODAL_PIN_COMFY_TORCH`, `COMFY_PROFILES`,
`MODAL_GPU`, and `MODAL_VOLUME_NAME` exactly as documented.

### Missing graph schema fields

The first correct Hemsworth graph failed prompt validation because it lacked:

```text
audio_routing=global
audio_time_window=0
reference_routing=ref_img
```

Restore these fields before submitting. This is a schema failure, not a model
quality result.

### Exact Audio Lock overflow

The 107-frame timeline accepts 142,400 samples. A 4.458344-second WAV supplied
142,667 samples and failed with:

```text
Timed audio supplied dialogue extends past the H3 target audio timeline
(142667 > 142400 samples)
```

Use the exact 4.450000-second H3-fit derivative and check sample count before
Modal upload.

### RDJ duration left at the four-second template

The first RDJ graph used duration `4.0`, so the 5.679-second audio failed
with:

```text
Timed audio supplied dialogue extends past the H3 target audio timeline
(181728 > 142400 samples)
```

Set the graph duration to the native audio/source duration before submitting.
After correction the case passed audio lock but hit the sampling timeout; that
timeout is not a model-quality verdict.

### Stale run artifacts after a failed retry

Reusing the same RDJ run root left an old failed history beside the corrected
retry. The local reassembly then reported:

```text
AssertionError: missing baseline_target.mp4 stream parts
```

Use a new dated retry directory for every failed Modal attempt, or archive the
failed directory before retrying. Never treat stale history, progress, or output
files as proof that the current graph ran.

### Diagnostic worker loss

The earlier native-attention measurement worker disappeared after `/prompt`.
Value-group indexing, full FP32 K/V copies, and callback handling were
corrected, but the logs did not distinguish hard OOM from CUDA-kernel/process
termination. That diagnostic is closed; do not revive it for baseline output.

### Non-fatal custom-node import warning

Workers may log:

```text
cannot import name 'NonCausalViT3DDecoder' ... comfyui-minimax-h3-audio-T8
```

The accepted H3 path does not use that node. Do not rebuild the image, install
a second VAE, or restart because of this warning. Continue only if live schema
checks and the requested graph complete normally.

### Streaming/reassembly failure

The runner streams `/view` output in 512-KiB chunks and reassembles the MP4
locally. Do not replace this with one giant payload transfer. A previous
one-payload path lost the generator after ComfyUI completed; that was transport
failure, not model failure.

### No explicit restart path

There is no reliable explicit restart operation for this Modal deployment. Do
not invent one, stop a live worker, deploy a duplicate server, or create a new
CUDA image to work around a mismatch. Stop at preflight, record the error, and
reuse the validated path on a fresh authorized run.

## Final decision

The completed comparison is recorded locally at
`runs/ref2va_score_bias_selection_20261213/README.md`. The dense native
baseline is the final current-weight production choice. Do not reopen score,
window, block, strength, routing, reference-competition, VAE, LoRA, backend,
resolution, or transcript experiments without a new trained checkpoint,
matching trained audio adapter, learned conditioning objective, or explicitly
new model path.

The separate mild color/brightness shift is a historical observation and is
explicitly out of scope for current lipsync work. Do not spend Modal credits
on BT.709 retagging, luma calibration, VAE changes, or player/display
debugging unless the operator explicitly reopens color as a separate task.
