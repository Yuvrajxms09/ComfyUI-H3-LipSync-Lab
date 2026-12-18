# MiniMax H3 Ref2VA Lipsync — production handoff

This is the short handoff for an engineering team integrating the validated
Ref2VA lipsync path into its own production service. It is not a Modal
deployment guide and it is not a research notebook.

## Executive summary

The selected ordinary-output path is:

~~~
VHS source video + external PCM16 mono WAV
        ↓
native MiniMax H3 Ref2VA graph
        ↓
LipForcing fixed edit mask + exact external-audio lock
        ↓
Score Bias 2 attention hook
        ↓
H3 VAE decode
        ↓
LipForcing notebook-equivalent mouth composite + AlignRestore
        ↓
final video/audio mux
~~~

Score Bias 2 is selected because it gives stronger movement on difficult cases.
Dense native Ref2VA remains the regression control. The postprocessor preserves
source pixels outside the editable mouth region and does not change H3
conditioning.

This is a validated engineering lane, not a claim that every input/audio pair
has perfect phoneme timing. The known Rap God failures on selected Jude and RDJ
cases remain documented model-quality limitations.

## What the dev team needs

The team does not need the whole Mac workspace, generated run directories,
private input videos, the existing Modal endpoint, or a copy of the persistent
Modal Volume. It needs the following reproducible source and asset contract.

### Required integration components

1. **MiniMax H3 runtime**

   - ComfyUI 0.39.0 baseline, validated against local source commit 459abce5d.
   - The H3 runtime changes currently applied to
     comfy/ldm/minimax/model.py and comfy_extras/nodes_minimax_h3.py.
   - These changes expose the H3 editable-row mask to the attention hook and
     keep the audio/video clock mapping explicit. Copying only the inference
     runner is insufficient; the changes must be applied as a reviewed patch
     or carried into the team's H3 integration.

2. **This custom-node repository**

   Required files are nodes.py, lipforcing_postprocess.py, trace_core.py, and
   pyproject.toml. Install this repository under
   ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab and restart ComfyUI.

   The graph also requires these managed custom-node packages. The validated
   setup script `colab_setup_ref2va_vhs_baseline.py` records the same pins:

   ~~~
   ComfyUI-VideoHelperSuite  775ae691ecbab6a6d09a2c186f95d130cf8a10d3
   ComfyUI-KJNodes           2a64f592a9b27166642527dd42f759bc73431286
   MaskVidExperiments        c32ed8c17e6fe892a174ebf25fe98b1317de97fb
   ComfyUI-H3-ExactAudioLock 559196913108ca9bb58abf6f1a3d06be369532e9
   ComfyUI-LipForcingMask    4ca0b1063c6b045e913d9b2652da4148f1721f8f
   ~~~

   Their repositories are, respectively, Kosinkadink/ComfyUI-VideoHelperSuite,
   kijai/ComfyUI-KJNodes, drozbay/MaskVidExperiments,
   badgids/ComfyUI-H3-ExactAudioLock, and
   Yuvrajxms09/ComfyUI-LipForcingMask on GitHub. Do not use moving HEADs for a
   production integration; pin these revisions or record the team's equivalent
   reviewed revisions.

3. **LipForcing assets and mask node**

   The integration also needs the ComfyUI-LipForcingMask node source and this
   pinned LipForcing checkout:

   ~~~
   repository: https://github.com/cvlab-kaist/LipForcing.git
   commit:    fc864771eb347ca3ccaaef9c0b583ff6ccc9f184
   fixed mask: weights/mask(1).png
   detector:   checkpoints/auxiliary/models/buffalo_l/
              det_10g.onnx
              2d106det.onnx
   ~~~

   The fixed mask template comes from
   `https://github.com/GYUabc123/Lip_Sync_mask.git` at commit
   `3dcc25eb66ed6401f48bfa2c8fe60fce655f55ab` and has SHA-256
   `76f71f29f1d6ba16b77d54cd4b756963cfba3a21a36a47753709b91507c2f61e`.

   The production mask contract has no mask growth or blur stage:

   ~~~
   fixed_mask_path = weights/mask(1).png
   onnx_provider = CPUExecutionProvider
   spatial_method = max
   temporal_method = max
   grow_spatial = 0
   grow_temporal = 0
   compression = auto
   ~~~

4. **Exact Audio Lock**

   The graph requires MiniMaxH3TimedAudio and MiniMaxH3ExactAudioLock. The
   team must carry the reviewed Exact Audio Lock implementation and the H3
   mask-layout compatibility patch. It must preserve the supplied waveform,
   use PCM16/32 kHz staging, and fail on an audio timeline overflow instead of
   silently changing speed.

5. **Pinned model assets**

   Required H3 assets:

   ~~~
   source repository: Comfy-Org/MiniMax-H3

   diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
   text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
   vae/minimax_h3_video_vae_fp16.safetensors
   vae/minimax_h3_audio_vae_fp32.safetensors
   ~~~

   Do not substitute the FL2VA checkpoint, INT8 video VAE, LoRA, or
   acceleration adapter.

   The validated CUDA/PyTorch dependency family is Torch 2.10.x with CUDA 13.0,
   torchao 0.16.x, torchvision 0.25.x, torchaudio 2.10.x, and torchcodec
   0.10.x. The custom-node dependencies are insightface 0.7.3,
   onnxruntime 1.18 or newer, kornia 0.7.2 or newer but below 1.0, einops
   0.7 or newer but below 1.0, and ffmpeg available on PATH. These should be
   installed into the team's existing ComfyUI environment rather than blindly
   replacing its CUDA stack.

6. **Inference client and workflow template**

   The canonical handoff copies of the orchestration code are kept in this
   repository under `scripts/`:

   ~~~
   scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py
   scripts/run_ref2va_persistent_lipforcing_alignrestore.py
   scripts/run_ref2va_persistent_baseline.py
   scripts/h3_duration_contract.py
   ~~~

   The reviewed API-graph template is the VHS Ref2VA template at
   `runs/ref2va_vhs_what_makes_people_attractive_despacito_baseline_1504x1088_20261215/graph_template.json`.
   The runner patches only the source/audio filenames, target canvas, frame
   count, duration expression, sampling steps, output prefix, and selected
   postprocess connection. It does not invent a new graph at runtime.

   The first is the selected ordinary lane. The second is the baseline control
   with the same postprocessor. The third is the dense baseline transport. The
   duration helper implements the internal H3 17k+5 grid and trims the final
   output to the requested duration.

   The reviewed API-graph template is
   `examples/ref2va_production_vhs_graph_template_api.json`. The runner patches
   only source/audio filenames, target canvas, frame count, duration
   expression, sampling steps, output prefix, and the selected postprocess
   connection. It does not invent a new graph at runtime.

   The runner performs upload, graph patching, live schema preflight, prompt
   submission, completed-history polling, output download, frame validation,
   and run_manifest.json creation. A queued prompt is not completion evidence.

## Fixed production settings

~~~
checkpoint:             minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE:              minimax_h3_video_vae_fp16.safetensors
audio VAE:              minimax_h3_audio_vae_fp32.safetensors
attention:              dense/default
steps:                  25
sampler:                res_multistep
scheduler:              simple
denoise:                1.0
seed:                   424242
generation FPS:         24
audio coupling:         0.05
reference coupling:     0.15
coupling blocks:        25..49
normalization:          enabled
energy gate:            enabled
reference subtraction:  steps 0..100
score bias:             2.0
score-bias time scale:  8.0
LoRA:                   none
acceleration adapter:   none
~~~

The selected manifest must prove score_bias_enabled=true, bias=2.0,
time_scale=8.0, and postprocess_node=LipForcingNotebookPostprocess. The
baseline control must prove score_bias_enabled=false.

## Duration and frame contract

The selected Score Bias runner and shared dense baseline transport expose a
user-facing duration independent of H3's internal frame grid:

1. Round the requested duration to the nearest native 24-FPS frame count.
2. Clone the final source frame to the next valid 17k+5 H3 frame count.
3. Pad or trim external audio to the corresponding H3 40-Hz timeline.
4. Run H3 on the padded internal grid.
5. Trim and remux to the requested frame count and duration.
6. Verify final frames, 24/1 FPS, video duration, and audio duration with
   ffprobe.

Padding is internal only and must never appear as extra user output.

## Modal reference environment

Modal is not required for the dev team's final production deployment. It was
the validated GPU execution environment. The self-contained reference files
needed to reproduce its asset bootstrap are kept in this repository under
`deployment/`:

~~~
deployment/populate_ref2va_volume.py
deployment/score_bias_multi_arm.py
~~~

The volume bootstrap stages the four H3 model files, the fixed LipForcing mask,
the two InsightFace detector files, and records SHA-256 hashes in
h3_ref2va_model_manifest.json. Credentials belong in the Modal secret
huggingface-secret; never commit them.

The Modal app name, endpoint, GPU, and Volume name are validation provenance,
not application dependencies. A non-Modal service should reproduce the same
source, model, node, and graph contract in its own runtime.

## Do not hand over as production dependencies

- the entire /Users/yuvraj/Desktop/minimax_h3 workspace;
- local absolute paths or virtual environments;
- generated MP4/WAV runs, except selected acceptance fixtures;
- the persistent Modal URL as an application API;
- historical score-bias controllers or temporary Modal runners;
- LoRAs, FL2VA weights, sparse attention, 30-FPS mode, or old experimental
  workflows;
- private credentials, Modal secrets, or Hugging Face tokens.

## Integration acceptance checklist

Before calling the port production-ready, the team should complete one smoke
run and verify:

- live schema exposes H3, LipForcing, Exact Audio Lock, coupling, and
  postprocess nodes;
- graph uses Ref2VA, fixed mask, 25 dense steps, and native 24 FPS;
- manifest proves the selected score-bias/postprocess settings;
- final frame count and duration equal the request;
- output audio is the supplied audio at the same speed;
- baseline control proves score_bias_enabled=false;
- no hidden source/audio substitution, model download, or fallback provider
  occurred.

## Packaging status

The handoff package is intentionally contained in this repository. Historical
run ledgers and the original Modal controller are provenance only; they are not
required source dependencies. The tracked handoff files are the custom nodes,
the production runners, the canonical API graph, the duration helper, the
score-bias hook, the Modal volume bootstrap, and the runtime patch files under
`patches/`.

The dev team should pin this repository commit together with the stated
ComfyUI and LipForcing revisions before integrating it. These are packaging and
reproducibility steps, not new inference experiments.
