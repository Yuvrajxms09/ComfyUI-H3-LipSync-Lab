# ComfyUI-H3-LipSync-Lab

Production handoff for the current MiniMax H3 Ref2VA lipsync lane.

## Start here

- Workflow: [examples/prod_1.json](examples/prod_1.json)
- Inference runner: [scripts/prod_script.py](scripts/prod_script.py)
- Modal image definition: [modal_deployment.py](modal_deployment.py)
- Context-window contract test: [tests/test_context_windows_contract.py](tests/test_context_windows_contract.py)
- Authoritative fresh-chat state: [docs/REF2VA_CURRENT_PRODUCTION_STATE_2026-12-21.md](docs/REF2VA_CURRENT_PRODUCTION_STATE_2026-12-21.md)

Use `prod_1.json` with `prod_script.py`. Do not substitute an older 25-step
workflow, a raw-audio six-step template, CodecOPSD pruning, or another LoRA.
The `LipForcingNotebookPostprocess`/AlignRestore node is mandatory in this
workflow; do not remove or bypass it.

## Working runtime contract

- ComfyUI `0.48.0` from the pinned
  [Yuvrajxms09/ComfyUI-H3-Ref2VA](https://github.com/Yuvrajxms09/ComfyUI-H3-Ref2VA)
  fork, revision `de86439a7ae440f1b3c66da92987423c31cddee5`.
- Native H3 packed-sequence MLP execution with `tensor_split(2)` for sequences
  above `8192` tokens; this is the native ComfyUI-side packed-sequence MLP
  memory optimization in the pinned H3 fork, not a runner-side patch.
- Official Ref2VA checkpoint, FP16 video VAE, and FP32 audio VAE.
- Pika H3 Flex Ref2VA LoRA, strength `1.0`.
- LCM sampler with six intervals and the fixed sigmas in `prod_1.json`.
- Score Bias `2.0`, time scale `8.0`.
- Audio/reference coupling `0.05/0.15`, blocks `25..49`, energy gate enabled,
  reference subtraction steps `0..100`.
- Fixed LipForcing mask, zero spatial/temporal mask growth, exact audio lock.
- Native `24 FPS`, seed `424242`, and notebook-parity
  `LipForcingNotebookPostprocess`/AlignRestore after VAE decode.

Enable the Score Bias hook in the ComfyUI worker environment. With the Modal
image builder, set both `H3_SCORE_BIAS_SERVICE=1` and
`H3_SCORE_BIAS_ACTIVE=1`. The implementation is in this Lab repository; it is
not a workflow JSON setting.

## Official context-window integration

The `main` branch now includes the official `MiniMaxH3ContextWindows` node in
`prod_1.json` and enforces it in `prod_script.py`. This is the model-native
context-window implementation from the pinned H3 runtime; it is not a compiled
memory-time, QKV-copy, temporal-group, or AIMD workaround.

The production graph contains exactly one context-window node between the H3
audio/reference coupling and `BasicGuider`, with these defaults:

```text
context_length=124
context_overlap=39
fuse_method=pyramid
freenoise=true
split_conds_to_windows=false
sequential_steps=0
carry_frames=5
```

`prod_script.py` rewrites and validates these values on every submission and
records them in the preflight and run manifest. The context windows preserve
the existing Score Bias, MelBand, LipForcing mask, exact-audio-lock,
AlignRestore, and one-time original-audio mux contract.

This is the preferred long-duration candidate, not a blanket promotion or a
short-clip speed claim. Promotion to the long-duration production path still
requires a completed `1920x1088`, `30.0s` render with completed history,
persisted raw/final artifacts, and visual review. A context-window graph being
present or a prompt being queued is not completion evidence.

## Overall logic

The graph and runner have different responsibilities:

```text
original input WAV
        │
        ▼
MelBandRoFormer vocals
        ├──► MiniMaxH3AddGuide
        └──► MiniMaxH3TimedAudio
                    │
                    ▼
             MiniMaxH3ExactAudioLock
                    │
                    ▼
             six-step Ref2VA video
                    │
                    ▼
 LipForcingNotebookPostprocess + AlignRestore
                    │
                    ▼
             CreateVideo

generated video + original input WAV
        │
        ▼
prod_script.py muxes the final MP4 soundtrack
```

MelBand vocals are conditioning-only. The delivered MP4 always uses the
original input audio. That final mux is implemented in `prod_script.py`; it is
not performed by `prod_1.json`. The notebook-parity mouth composite and
AlignRestore stage are performed by `prod_1.json` after VAE decode and before
`CreateVideo`.

The runner also stages the inputs, patches the source/duration fields, checks
the live `/object_info` schema, waits for completed `/history`, downloads the
generated video, muxes the original audio, verifies the final frame count, and
writes the run manifest. The workflow does not perform the final mux; that is
owned by `prod_script.py`.

### Arbitrary requested durations

Pass `--duration <seconds>` to `prod_script.py` when the delivered clip must
have a specific duration. The runner handles H3's internal frame contract:

1. It rounds the request to the nearest native 24-FPS frame count.
2. It pads the source video and conditioning audio to the smallest valid H3
   frame count, `17*k + 5`, for inference.
3. It runs the production graph on that padded timeline.
4. It trims the generated video back to the requested frame count and muxes
   the original input audio into the delivered MP4.

This supports any positive requested duration at native 24-FPS precision. The
output duration is therefore quantized to whole frames: for example, `4.4`
seconds becomes 106 frames (`4.416667` seconds), while `4.458333` seconds is
107 frames (`4.458333` seconds). The internal H3 padding is recorded in the
run manifest and is not present in the delivered file.

### Tested duration limits

These are empirical limits for this production lane on the tested
`RTX-PRO-6000` worker, not claims about a hard theoretical H3 maximum:

- The historical explicit no-MLP patch OOM'd on a tested `1920x1088`, `10.0s`
  attempt. Native `tensor_split(2)` completed the same 1080-class lane at
  `10.0s` and `15.0s` with no observed quality regression in the matched
  operator review.
- 1080-class (`1920x1088`): `15.0s` completed successfully. The full run took
  approximately 55 minutes because the 1080-class sequence is highly
  VRAM-intensive. This is the longest successful 1080-class run tested so far,
  not a hard maximum. Separate `20.0s` and `25.0s` attempts on the native
  `tensor_split(2)` production path both failed with CUDA out of memory, as did
  a separate `30.0s` attempt. These are run-specific failures, not a claim that
  every `20s` or `25s` render is impossible.
- 720-class (`1248x704`): `20.0s` completed successfully. This is the longest
  720-class result tested in this workspace, not a proven maximum. A longer
  30s attempt also OOM'd in one tested configuration.

For the exact run manifests, preflight evidence, and Modal reproduction
contract, see
[`docs/REF2VA_PIKA_FLEX6_TENSOR_SPLIT_PRODUCTION_2026-12-20.md`](docs/REF2VA_PIKA_FLEX6_TENSOR_SPLIT_PRODUCTION_2026-12-20.md).
For the exact 20-second and 25-second OOM evidence and prompt IDs, see
[`docs/REF2VA_DURATION_LIMITS_2026-12-21.md`](docs/REF2VA_DURATION_LIMITS_2026-12-21.md).

## Repositories to install

Use these repositories and revisions. Do not start from stock ComfyUI; use the
pinned H3 fork so the runtime and model source match the tested deployment.

> [!IMPORTANT]
>
> **MANDATORY: USE THE PINNED H3 COMFYUI REPOSITORY BELOW.**
>
> **Clone `Yuvrajxms09/ComfyUI-H3-Ref2VA` at the pinned revision.** The
> version number alone is not sufficient for this production workflow.

### ComfyUI runtime

```bash
git clone https://github.com/Yuvrajxms09/ComfyUI-H3-Ref2VA.git /path/to/ComfyUI
git -C /path/to/ComfyUI checkout --detach de86439a7ae440f1b3c66da92987423c31cddee5
```

### Required custom nodes

Install these under `/path/to/ComfyUI/custom_nodes/`:

- [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite),
  revision `775ae691ecbab6a6d09a2c186f95d130cf8a10d3`.
- [MaskVidExperiments](https://github.com/drozbay/MaskVidExperiments),
  revision `c32ed8c17e6fe892a174ebf25fe98b1317de97fb`.
- [ComfyUI-H3-ExactAudioLock-H3](https://github.com/Yuvrajxms09/ComfyUI-H3-ExactAudioLock-H3),
  revision `302180ef99ed228fc9364750ab28661479460acb`.
- [ComfyUI-LipForcingMask](https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask),
  revision `4ca0b1063c6b045e913d9b2652da4148f1721f8f`.
- [ComfyUI-MelBandRoFormer](https://github.com/kijai/ComfyUI-MelBandRoFormer),
  revision `92c86854e6654f4aacc97484471af95c98ea16d4`.
- This repository, [ComfyUI-H3-LipSync-Lab](https://github.com/Yuvrajxms09/ComfyUI-H3-LipSync-Lab),
  at the production `main` branch.

The patched ComfyUI fork supplies the native H3 nodes. ExactAudioLock supplies
`MiniMaxH3TimedAudio` and `MiniMaxH3ExactAudioLock`. This Lab supplies the H3
coupling/Score Bias implementation and the production workflow/runner.

Install [LipForcing](https://github.com/cvlab-kaist/LipForcing) separately at
`/path/to/LipForcing`, revision
`fc864771eb347ca3ccaaef9c0b583ff6ccc9f184`.

## Required assets

Place these files in the standard ComfyUI model tree:

```text
models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
models/diffusion_models/MelBandRoformer_fp16.safetensors
models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
models/vae/minimax_h3_video_vae_fp16.safetensors
models/vae/minimax_h3_audio_vae_fp32.safetensors
models/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
```

Place the fixed LipForcing assets at:

```text
/path/to/LipForcing/weights/mask(1).png
/path/to/LipForcing/checkpoints/auxiliary/models/buffalo_l/det_10g.onnx
/path/to/LipForcing/checkpoints/auxiliary/models/buffalo_l/2d106det.onnx
```

The checkpoint sources are [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
and [Kijai/MelBandRoFormer_comfy](https://huggingface.co/Kijai/MelBandRoFormer_comfy).
The Pika adapter is fetched from
[Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) at
revision `ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56` by the Modal volume
bootstrap. Do not substitute the INT8 video VAE, FL2VA weights, or another
adapter.

## Run the production client

Start the patched ComfyUI worker with Score Bias enabled, then run:

```bash
python scripts/prod_script.py \
  --base-url https://<ComfyUI-endpoint> \
  --source /path/to/source.mp4 \
  --audio /path/to/speech.wav \
  --template examples/prod_1.json \
  --run-dir runs/<unique-run-name> \
  --resolution 1248x704 \
  --duration 4.458333
```

Use a new, empty `--run-dir` for every run. The runner derives the frame count
from `--duration` when supplied (or from the staged input otherwise) and keeps
the output at native 24 FPS. `prod_script.py` uses MelBand vocals only for
conditioning; it always muxes the original `--audio` file into the final MP4.

Before accepting a run, require all of the following:

1. ComfyUI reports version `0.48.0` and the active H3 model source contains
   the native `tensor_split(2)` MLP path.
2. `/object_info` exposes every node in `prod_1.json` and the Pika LoRA.
   This must include `LipForcingNotebookPostprocess`.
3. `/history/{prompt_id}` reports `execution_success`.
4. `run_manifest.json` reports six steps, native `tensor_split(2)` MLP,
   exactly one `MiniMaxH3ContextWindows` node with the defaults above, MelBand
   conditioning, `postprocess_node=LipForcingNotebookPostprocess`, original-
   audio muxing, the requested resolution, and the expected duration; the
   worker preflight/logs prove that Score Bias is active.
5. `ffprobe` confirms the final MP4 has the expected frame count, 24 FPS,
   duration, and original soundtrack.

## Modal image builder

Modal is an infrastructure option, not part of the API runner. The complete
Modal image/app definition is [modal_deployment.py](modal_deployment.py).

```text
modal_deployment.py
```

It owns the ComfyUI/Torch image, pinned custom nodes, LipForcing runtime,
mounted Modal Volume, and model-linking steps. The Lab runner does not build
the image and does not download model weights.

The checked-in deployer is a persistent ComfyUI web app (`timeout=10800`,
`scaledown_window=900`); `modal deploy` by itself does not submit a detached
inference job or persist a per-run completion manifest. For long renders, the
worker/controller must own completion, artifact persistence, and recovery of
the prompt ID. Do not treat a queued prompt or a still-running web app as a
completed render.

The image definition intentionally pins the Lab custom-node layer to the
validated runtime revision `8096cc1acfd2a06289e656e5de6ddc25fe28d671`.
Updating this repository's workflow or runner does not rebuild an already
deployed image; redeploy after changing the image pin or any custom-node code.

For the Modal volume bootstrap, use
[`deployment/populate_ref2va_volume.py`](deployment/populate_ref2va_volume.py)
after authenticating the intended Modal account. Keep the volume populated
before deploying the worker; do not make the inference runner download weights.
The bootstrap stages every model required by `prod_1.json`, including the
Pika six-step Ref2VA LoRA, and records each file in
`/cache/h3_ref2va_model_manifest.json`.

```bash
python -m pip install modal
modal setup
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync \
  modal run deployment/populate_ref2va_volume.py
MODAL_GPU=RTX-PRO-6000 \
MODAL_VOLUME_NAME=hf-hub-cache-ref2va-lipsync \
  modal deploy modal_deployment.py
```

## Out of scope

- The dense 25-step no-LoRA graph is a regression control, not this speed lane.
- CodecOPSD pruning plus its LoRA is rejected for this lipsync graph.
- Non-Pika LoRAs are rejected because they damaged mouth/teeth texture.
- AlignRestore is part of the `prod_1.json` production contract. Do not add a
  second mux, a different VAE, or a different FPS without a separately
  labelled experiment.
