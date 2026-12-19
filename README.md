# ComfyUI-H3-LipSync-Lab

Production handoff for the MiniMax H3 Ref2VA lipsync pipeline.

## Current production lane

The selected speed/quality lane is:

~~~text
ComfyUI package v0.39.0
V5 H3 model.py/nodes_minimax_h3.py overlay
explicit no-MLP patch
official Ref2VA checkpoint
FP16 video VAE + FP32 audio VAE
dense/default attention
Pika H3 Flex Ref2VA LoRA, strength 1.0
LCM sampler, six sampling intervals
Score Bias 2.0, time scale 8.0
audio/reference coupling .05/.15, blocks 25..49
energy gate enabled, reference subtraction steps 0..100
fixed LipForcing mask, zero mask growth
exact supplied audio lock
raw audio path
no MelBand conditioning node
no AlignRestore/postprocess node
no second audio mux
native 24 FPS
seed 424242
~~~

The dense 25-step no-LoRA lane remains the regression control. It is retained
for A/B checks and must not be silently replaced by the six-step lane.

The direct, non-Modal installation procedure is
[REF2VA_V5_NON_MODAL_INSTALL_2026-12-19.md](docs/REF2VA_V5_NON_MODAL_INSTALL_2026-12-19.md).
It uses the pinned [V5 H3 overlay](runtime/v5_h3_overlay/README.md) and the
deterministic [runtime installer](scripts/install_ref2va_v5_runtime.sh).
The native Score Bias hook is installed separately by
[install_ref2va_score_bias2_hook.sh](scripts/install_ref2va_score_bias2_hook.sh).

## Version and source model

Use ComfyUI v0.39.0 as the package/runtime base. Do not use latest and do not
replace this lane with a full ComfyUI v0.48.0 checkout.

Stock v0.39.0 does not contain the later H3 tensor_split(2) MLP branch, but it
also does not expose the per-packed-row mask metadata consumed by the Lab
coupling. The tested runtime therefore overlays the two V5 H3 source files
from the pinned overlay directory and then applies the no-MLP patch.

The effective runtime is:

~~~text
ComfyUI v0.39.0 package
+ runtime/v5_h3_overlay/comfy/ldm/minimax/model.py
+ runtime/v5_h3_overlay/comfy_extras/nodes_minimax_h3.py
+ patches/minimax_h3_disable_mlp_chunking.patch
~~~

The overlay is not a complete ComfyUI checkout. Its two files are hash-pinned
in runtime/v5_h3_overlay/SHA256SUMS.

## Direct installation

Install ComfyUI v0.39.0 and install this repository as
`/path/to/ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab`, together with the
pinned custom nodes listed below. Then run from this repository checkout:

~~~bash
./scripts/install_ref2va_v5_runtime.sh /path/to/ComfyUI
./scripts/install_ref2va_score_bias2_hook.sh /path/to/ComfyUI
~~~

The installer:

1. refuses a ComfyUI version other than 0.39.0;
2. verifies the overlay hashes;
3. copies the V5 H3 model and node files;
4. applies the no-MLP patch to the copied model;
5. verifies the row-mask metadata and full-sequence MLP call;
6. fails if an active tensor_split(2) branch remains.

The second installer requires that LipSync Lab checkout to exist. It copies
the fixed Score Bias 2.0 / time-scale 8.0
implementation to the LipSync Lab custom node and applies
patches/enable_score_bias2_lab_hook.patch to its nodes.py. Start the selected
lane with `H3_SCORE_BIAS_ACTIVE=1`; leave that variable unset or set it to `0`
only for the 25-step regression control. Score Bias is a Python attention
hook, not a workflow JSON option.

Do not manually copy the full local ComfyUI checkout. Do not apply the
no-MLP patch before the V5 overlay.

## Runtime patches and their targets

Use these patches in the following roles:

| Patch | Target | Installation |
| --- | --- | --- |
| patches/minimax_h3_disable_mlp_chunking.patch | Overlaid comfy/ldm/minimax/model.py | Applied automatically by scripts/install_ref2va_v5_runtime.sh |
| patches/enable_score_bias2_lab_hook.patch | LipSync Lab nodes.py | Applied automatically by scripts/install_ref2va_score_bias2_hook.sh |
| patches/ComfyUI-H3-ExactAudioLock-h3-mask-layout.patch | ComfyUI-H3-ExactAudioLock/__init__.py | Apply inside that custom-node checkout |
| patches/minimax_h3_ref2va_runtime.patch | Portable stock-to-Ref2VA H3 timing/mask delta | Provenance/alternative patch path; do not apply after installing the pinned overlay |

For the Exact Audio Lock patch:

~~~bash
cd /path/to/ComfyUI/custom_nodes/ComfyUI-H3-ExactAudioLock
patch -p1 < /path/to/ComfyUI-H3-LipSync-Lab/patches/ComfyUI-H3-ExactAudioLock-h3-mask-layout.patch
~~~

The workflow JSON cannot disable MLP chunking. That behavior is controlled by
the runtime source patch. The workflow JSON also cannot install Score Bias;
that behavior is controlled by the Lab attention hook and its environment
flag.

## Required model assets

The Ref2VA checkpoint and VAEs must be installed in the standard ComfyUI model
directories:

~~~text
models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
models/vae/minimax_h3_video_vae_fp16.safetensors
models/vae/minimax_h3_audio_vae_fp32.safetensors
models/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
~~~

Use FP16 video VAE and FP32 audio VAE. Do not substitute FL2VA weights, the
INT8 video VAE, rejected non-Pika LoRAs, or acceleration adapters.

The fixed LipForcing assets are also required:

~~~text
weights/mask(1).png
checkpoints/auxiliary/models/buffalo_l/det_10g.onnx
checkpoints/auxiliary/models/buffalo_l/2d106det.onnx
~~~

## Required custom nodes

Install these pinned repositories under ComfyUI/custom_nodes:

| Package | Repository | Revision |
| --- | --- | --- |
| VideoHelperSuite | https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite | 775ae691ecbab6a6d09a2c186f95d130cf8a10d3 |
| MaskVidExperiments | https://github.com/drozbay/MaskVidExperiments | c32ed8c17e6fe892a174ebf25fe98b1317de97fb |
| Exact Audio Lock | https://github.com/badgids/ComfyUI-H3-ExactAudioLock | 559196913108ca9bb58abf6f1a3d06be369532e9 |
| LipForcingMask | https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask | 4ca0b1063c6b045e913d9b2652da4148f1721f8f |
| LipSync Lab | this repository | current checked-out revision |

Also install LipForcing from https://github.com/cvlab-kaist/LipForcing at
revision fc864771eb347ca3ccaaef9c0b583ff6ccc9f184.

## Workflow and runner

Use the API workflow:

[examples/ref2va_production_pika_flex6_no_mlp_vhs_graph_template_api.json](examples/ref2va_production_pika_flex6_no_mlp_vhs_graph_template_api.json)

Use the client:

[scripts/run_ref2va_persistent_pika_flex6_no_mlp.py](scripts/run_ref2va_persistent_pika_flex6_no_mlp.py)

The graph has:

- LoraLoaderModelOnly with pika_h3_flex_ref2va_comfy_bf16.safetensors,
  strength 1.0;
- LCM sampler and manual sigmas
  1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0;
- Score Bias 2.0 and time scale 8.0;
- coupling .05/.15, blocks 25..49, normalized residuals, energy gate on;
- fixed zero-growth LipForcing mask and exact audio lock;
- raw audio conditioning, without MelBand;
- no notebook AlignRestore/postprocess node;
- no post-inference audio mux;
- native 24 FPS and seed 424242.

The exact audio-lock stream is delivered through CreateVideo. The runner does
not add a second soundtrack.

## Deployment preflight

Before accepting traffic, verify:

1. /system_stats reports ComfyUI 0.39.0.
2. The active H3 model.py contains the row-mask fields and no active
   tensor_split(2).
3. /object_info exposes every class used by the workflow.
4. LoraLoaderModelOnly lists the Pika LoRA filename.
5. A smoke prompt completes in /history/{prompt_id}.
6. ffprobe confirms the requested resolution, native 24 FPS, frame count,
   duration, and exact supplied audio stream.

Save the preflight, submitted graph, prompt response, completed history,
output descriptors, output file, and run_manifest.json. A queued prompt or a
workflow file is not execution proof.

## Rejected branches

CodecOPSD pruning plus CodecOPSD LoRA is rejected for this lipsync graph.
Non-Pika LoRAs and acceleration adapters that damaged mouth/teeth appearance
remain out of scope. Do not reopen those branches without an explicit new A/B.

Modal was used for the historical evidence runs, but it is not required for
the development-team deployment described here. The direct ComfyUI procedure
above is the source of truth.

Detailed provenance and the V2/V5 source audit are in:

- [REF2VA_PIKA_FLEX6_NO_MLP_PRODUCTION_2026-12-19.md](docs/REF2VA_PIKA_FLEX6_NO_MLP_PRODUCTION_2026-12-19.md)
- [REF2VA_V2_V5_MLP_VERSION_AUDIT_2026-12-19.md](docs/REF2VA_V2_V5_MLP_VERSION_AUDIT_2026-12-19.md)
