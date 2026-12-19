# ComfyUI-H3-LipSync-Lab

Repository and workflow handoff for the MiniMax H3 Ref2VA lipsync runtime.

## Verified six-step runtime

The currently verified speed/quality configuration is the Pika H3 Flex
six-step lane:

```text
ComfyUI 0.39.0 from the Yuvrajxms09 fork
V5 H3 model.py and nodes_minimax_h3.py already committed in that fork
No-MLP behavior already committed in model.py
Historical V5 Lab nodes.py/trace_core.py with the Score Bias hook
Official Ref2VA checkpoint
FP16 video VAE and FP32 audio VAE
Pika H3 Flex Ref2VA LoRA, strength 1.0
LCM sampler with six denoising intervals
Score Bias 2.0, time scale 8.0
Audio/reference coupling 0.05/0.15, blocks 25..49
Energy gate enabled, reference subtraction steps 0..100
Fixed LipForcing mask, zero mask growth, exact audio lock
Raw audio path; no MelBand, AlignRestore, postprocess, or second mux
Native 24 FPS, seed 424242
```

The dense 25-step no-LoRA graph remains the regression control. Do not
silently replace that control with the six-step experiment.

## Important: use the pinned repositories directly

The tested runtime is repository-based. Do not apply the patch files in
`patches/`, run the old runtime installers, or manually copy files into an
official ComfyUI checkout. The required changes are already committed in the
repositories below.

### 1. Clone the patched ComfyUI fork

```bash
git clone https://github.com/Yuvrajxms09/ComfyUI-H3-Ref2VA.git /path/to/ComfyUI
git -C /path/to/ComfyUI checkout --detach 3c0493b9dd0737cb1036cd3cbb9e26f329b44b34
```

This fork is the ComfyUI 0.39.0 runtime used for the verified output. It
contains the V5 H3 model/node overlay and the explicit full-sequence MLP
behavior. No separate no-MLP patch is required.

### 2. Clone the pinned custom nodes

```bash
git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
  /path/to/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite
git -C /path/to/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite \
  checkout --detach 775ae691ecbab6a6d09a2c186f95d130cf8a10d3

git clone https://github.com/drozbay/MaskVidExperiments.git \
  /path/to/ComfyUI/custom_nodes/MaskVidExperiments
git -C /path/to/ComfyUI/custom_nodes/MaskVidExperiments \
  checkout --detach c32ed8c17e6fe892a174ebf25fe98b1317de97fb

git clone https://github.com/Yuvrajxms09/ComfyUI-H3-ExactAudioLock-H3.git \
  /path/to/ComfyUI/custom_nodes/ComfyUI-H3-ExactAudioLock
git -C /path/to/ComfyUI/custom_nodes/ComfyUI-H3-ExactAudioLock \
  checkout --detach 302180ef99ed228fc9364750ab28661479460acb

git clone https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask.git \
  /path/to/ComfyUI/custom_nodes/ComfyUI-LipForcingMask
git -C /path/to/ComfyUI/custom_nodes/ComfyUI-LipForcingMask \
  checkout --detach 4ca0b1063c6b045e913d9b2652da4148f1721f8f

git clone https://github.com/Yuvrajxms09/ComfyUI-H3-LipSync-Lab.git \
  /path/to/ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab
git -C /path/to/ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab \
  checkout --detach 79ff47d167d4bda138f2506b3e024a144d134bb1
```

The ExactAudioLock fork contains the H3 mask-layout change. The Lab revision
contains the historical V5 `nodes.py`/`trace_core.py` runtime and the Score
Bias hook. There is no custom-node patch step.

Install LipForcing separately at `/path/to/LipForcing`:

```bash
git clone https://github.com/cvlab-kaist/LipForcing.git /path/to/LipForcing
git -C /path/to/LipForcing checkout --detach fc864771eb347ca3ccaaef9c0b583ff6ccc9f184
```

## Required model assets

Place these files in the standard ComfyUI model directories:

```text
models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
models/vae/minimax_h3_video_vae_fp16.safetensors
models/vae/minimax_h3_audio_vae_fp32.safetensors
models/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
```

The fixed LipForcing assets are:

```text
LipForcing/weights/mask(1).png
LipForcing/checkpoints/auxiliary/models/buffalo_l/det_10g.onnx
LipForcing/checkpoints/auxiliary/models/buffalo_l/2d106det.onnx
```

The six-step graph does not use MelBand. Add the MelBand weight only when
running the separate 25-step MelBand control workflow.

## Workflow and client

Use the six-step API workflow:

[examples/ref2va_production_pika_flex6_no_mlp_vhs_graph_template_api.json](examples/ref2va_production_pika_flex6_no_mlp_vhs_graph_template_api.json)

Use the matching API client:

[scripts/run_ref2va_persistent_pika_flex6_no_mlp.py](scripts/run_ref2va_persistent_pika_flex6_no_mlp.py)

Set `H3_SCORE_BIAS_ACTIVE=1` for the verified lane. Score Bias is implemented
in the Lab repository; it is not a workflow JSON setting and does not require
a runner-file monkey patch.

## Runtime preflight

Before accepting a render, verify:

1. ComfyUI reports `0.39.0`.
2. The active ComfyUI checkout is the pinned `ComfyUI-H3-Ref2VA` commit.
3. The custom nodes are the pinned revisions above, especially Lab and
   ExactAudioLock.
4. `/object_info` exposes every class used by the workflow and the Pika LoRA
   is present.
5. The prompt reaches `execution_success` in `/history/{prompt_id}`.
6. `ffprobe` confirms resolution, 24 FPS, frame count, duration, and the
   supplied audio stream.

A queued prompt or a workflow file is not execution proof.

## Scope and rejected branches

The Pika six-step path is the verified speed/quality candidate. CodecOPSD
pruning plus CodecOPSD LoRA and the previously tested non-Pika LoRAs are
rejected for this lipsync graph because they damaged mouth/teeth quality.
Do not reopen them without a new labelled A/B.

Modal was used to validate the repository-based runtime, but it is not
required for deployment. Any ComfyUI service is acceptable if it uses these
same repository revisions, assets, workflow, and runtime contract.
