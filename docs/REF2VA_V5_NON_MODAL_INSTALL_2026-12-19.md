# Non-Modal V5 Ref2VA deployment

This is the reproducible installation path for a development or production
team running ComfyUI directly. Modal is not required and is not part of this
procedure.

## Runtime contract

Install and pin ComfyUI v0.39.0. Do not use latest and do not substitute a
full ComfyUI v0.48.0 checkout for this lane.

The tested H3 runtime is:

~~~text
ComfyUI package v0.39.0
V5 H3 model.py/nodes_minimax_h3.py overlay from the pinned runtime directory
explicit no-MLP patch applied after the overlay
official Ref2VA checkpoint
FP16 video VAE
FP32 audio VAE
dense/default attention
~~~

The H3 overlay is required because stock v0.39.0 does not expose the
per-packed-row mask metadata consumed by the LipSync Lab coupling. The overlay
also contains the tested H3 compatibility changes. The overlay base model
contains the later MLP chunk branch, so the no-MLP patch must be applied after
the overlay.

## Installation

Install this repository as
`/path/to/ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab`, install the pinned
custom nodes below, and then run these commands from this repository checkout
after installing ComfyUI v0.39.0:

~~~bash
./scripts/install_ref2va_v5_runtime.sh /path/to/ComfyUI
./scripts/install_ref2va_score_bias2_hook.sh /path/to/ComfyUI
~~~

The installer refuses any ComfyUI version other than 0.39.0, verifies the
overlay hashes, copies the two H3 files, applies
patches/minimax_h3_disable_mlp_chunking.patch, and verifies:

- minimax_h3_video_row_mask and the related audio/video row-time fields are
  present;
- no active tensor_split(2) branch remains;
- the full-sequence self.mlp(h) call is present.

The overlay files and their hashes are in
runtime/v5_h3_overlay/README.md and runtime/v5_h3_overlay/SHA256SUMS.

The second command installs the fixed native Score Bias 2.0 / time-scale 8.0
hook. The hook is committed directly in this Lab revision as `score_bias.py`,
and `nodes.py` contains the matching import and call. The installer copies and
verifies those committed files; it does not modify source code at install time.
This is a code-level attention hook, not a workflow setting.

## Runtime patches

Use the installer above for the H3 model/node overlay and no-MLP patch. The
remaining compatibility patch is applied to the Exact Audio Lock custom-node
checkout:

~~~bash
cd /path/to/ComfyUI/custom_nodes/ComfyUI-H3-ExactAudioLock
patch -p1 < /path/to/ComfyUI-H3-LipSync-Lab/patches/ComfyUI-H3-ExactAudioLock-h3-mask-layout.patch
~~~

Launch the selected six-step lane with Score Bias enabled:

~~~bash
H3_SCORE_BIAS_ACTIVE=1 python main.py
~~~

For the 25-step regression control, use the same installation but set
H3_SCORE_BIAS_ACTIVE=0 (or leave it unset). Do not run both modes in one
worker process without restarting or deliberately changing the environment.

patches/minimax_h3_ref2va_runtime.patch is the historical portable diff that
documents the H3 timing and row-mask changes relative to stock v0.39.0. When
using the pinned V5 overlay installer, do not apply that diff a second time;
its changes are already included in the overlay snapshot.

Install the LipSync Lab repository as a custom node at the checked-out
revision, together with the pinned dependencies listed in the root README.
The Pika LoRA must be available as:

~~~text
models/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors
~~~

## Workflow and runner

Use:

- workflow: examples/ref2va_production_pika_flex6_no_mlp_vhs_graph_template_api.json
- runner: scripts/run_ref2va_persistent_pika_flex6_no_mlp.py

The workflow is intentionally:

- Pika H3 Flex Ref2VA LoRA, strength 1.0;
- LCM sampler;
- manual sigmas 1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0;
- six sampling intervals;
- Score Bias 2.0, time scale 8.0;
- audio/reference coupling .05/.15, blocks 25..49;
- energy gate enabled, reference subtraction steps 0..100;
- fixed LipForcing mask, zero mask growth;
- exact supplied audio lock;
- raw audio conditioning, no MelBand node;
- no AlignRestore/postprocess node;
- no second audio mux;
- native 24 FPS, seed 424242.

## Preflight before accepting output

Start ComfyUI only after the overlay and patches are installed. Then verify:

1. /system_stats reports ComfyUI 0.39.0.
2. The active model.py has the row-mask fields and no tensor_split(2).
3. /object_info exposes every class in the workflow, including
   LoraLoaderModelOnly and MiniMaxH3ExactAudioLock.
4. LoraLoaderModelOnly lists the Pika LoRA filename.
5. A smoke prompt reaches completed /history/{prompt_id}.
6. The downloaded MP4 is checked with ffprobe for resolution, native 24 FPS,
   frame count, duration, and the exact supplied audio stream.

Do not claim parity from a queued prompt or a workflow file alone. Save the
preflight, submitted graph, prompt response, completed history, output, and
run_manifest.json for each deployment smoke test.
