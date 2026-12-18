# ComfyUI-H3-LipSync-Lab

Production handoff for the validated MiniMax H3 Ref2VA lipsync workflow.

## Start here

- [Download the final MelBand + Score Bias 2 + AlignRestore API workflow](examples/ref2va_production_score_bias_melband_alignrestore_vhs_graph_template_api.json)
- [Run the production workflow](scripts/run_ref2va_persistent_score_bias_melband_alignrestore.py)

The production flow is VHS source video plus the original input audio. The
submitted graph has two audio paths: raw uploaded audio enters
`MiniMaxH3AddGuide` as `cond_audio`, while the same upload passes through
MelBand RoFormer, `MiniMaxH3TimedAudio`, and `MiniMaxH3ExactAudioLock` for the
timed/locked AV-latent path. It then runs native Ref2VA, the fixed LipForcing
mask, Score Bias 2, and notebook-parity mouth compositing plus AlignRestore. The runner
muxes the original input audio back into the final output; the separated vocal
stem is never used as the delivered soundtrack.

## Runtime patches

Apply these patches to the matching ComfyUI/runtime checkout before starting
the worker:

- [MiniMax H3 runtime patch](patches/minimax_h3_ref2va_runtime.patch) — keeps
  H3’s audio/video timing mapping explicit and exposes the packed H3 row-mask
  metadata consumed by the LipSync Lab attention coupling. The production
  default remains 24 FPS and therefore keeps the validated `40/24` mapping.
- [Exact Audio Lock mask-layout patch](patches/ComfyUI-H3-ExactAudioLock-h3-mask-layout.patch)
  — adapts the standard ComfyUI/MVEx video mask layout to H3’s latent mask
  layout so the LipForcing edit mask is accepted by Exact Audio Lock.

These are compatibility/glue patches. They do not perform MelBand separation,
Score Bias 2, or AlignRestore. Those behaviors come from the custom nodes,
worker hook, and workflow listed below.

## Weights and runtime assets

Use this single Modal bootstrap to populate the complete production Volume:
[deployment/populate_ref2va_volume.py](deployment/populate_ref2va_volume.py).
It stages the H3 weights, MelBand audio-conditioning weight, LipForcing mask,
InsightFace detector/landmark assets, and the SHA-256 manifest in one step.

H3 weights from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3):

- diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
- text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
- vae/minimax_h3_video_vae_fp16.safetensors
- vae/minimax_h3_audio_vae_fp32.safetensors

Audio-conditioning weight from
[Kijai/MelBandRoFormer_comfy](https://huggingface.co/Kijai/MelBandRoFormer_comfy):

- diffusion_models/MelBandRoformer_fp16.safetensors

Do not substitute FL2VA weights, the INT8 video VAE, LoRAs, or acceleration
adapters.

These are the four H3 model files. The lipsync runtime also requires these
auxiliary LipForcing and AlignRestore assets:

- `weights/mask(1).png` — fixed LipForcing mouth mask
- `checkpoints/auxiliary/models/buffalo_l/det_10g.onnx` — InsightFace face detector
- `checkpoints/auxiliary/models/buffalo_l/2d106det.onnx` — InsightFace 106-point facial landmark model

The two ONNX files locate and align the face for masking and postprocessing;
they are not additional H3 generation weights.

## Required custom nodes

Install these pinned repositories under ComfyUI/custom_nodes:

| Package | Repository | Revision |
| --- | --- | --- |
| VideoHelperSuite | [GitHub](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | 775ae691ecbab6a6d09a2c186f95d130cf8a10d3 |
| MaskVidExperiments | [GitHub](https://github.com/drozbay/MaskVidExperiments) | c32ed8c17e6fe892a174ebf25fe98b1317de97fb |
| Exact Audio Lock | [GitHub](https://github.com/badgids/ComfyUI-H3-ExactAudioLock) | 559196913108ca9bb58abf6f1a3d06be369532e9 |
| LipForcingMask | [GitHub](https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask) | 4ca0b1063c6b045e913d9b2652da4148f1721f8f |
| MelBand RoFormer | [GitHub](https://github.com/kijai/ComfyUI-MelBandRoFormer) | 92c86854e6654f4aacc97484471af95c98ea16d4 |
| LipSync Lab | this repository | current `main` handoff |

Also install [LipForcing](https://github.com/cvlab-kaist/LipForcing) at
`fc864771eb347ca3ccaaef9c0b583ff6ccc9f184`.

## Why the LipSync Lab repository is required

The Lab repository is both a ComfyUI custom-node package and the client-side
handoff:

- its node code provides H3 audio/reference coupling,
  `LipForcingNotebookPostprocess`, and trace support;
- its workflow and runner provide the fixed Score Bias 2 graph, duration
  contract, input staging, history collection, and original-audio muxing.

The runtime patches only provide H3/mask compatibility. They do not implement
the lipsync behavior. In another environment, install this repository as a
custom node and run its client against a compatible ComfyUI API endpoint. The
Modal builder is optional if that environment can provide the same runtime
patches, custom nodes, weights, and Score Bias 2 hook.

Validated runtime: ComfyUI 0.39.0, Torch 2.10.x, CUDA 13.0, dense/default
attention, FP16 video VAE, FP32 audio VAE, and ffmpeg.

Fixed generation settings: 25 steps, res_multistep/simple, denoise 1.0, seed
424242, 24 FPS, audio/reference coupling 0.05/0.15, blocks 25..49, Score Bias
2.0, time scale 8.0, energy gate enabled, and no LoRA or adapter. MelBand is
conditioning-only; final audio is always the original input audio.

## Current optimization priority

The current engineering priority is inference speed. Benchmark ComfyUI
execution time from `execution_start` to `execution_success` separately from
end-to-end local output finalization. Keep the production settings above fixed
for speed A/B tests and verify that mouth/teeth quality, duration, FPS, and
audio identity remain unchanged.

All non-Pika LoRAs tried in this project degraded natural mouth/teeth quality
and are rejected. Do not retry them. Pika is the only permitted LoRA candidate,
and only in a separately labelled experiment; the production workflow remains
no-LoRA unless a completed Pika comparison is explicitly accepted.

### Speedup research references

The two required references for the speed work are:

- [CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD) — H3 Ref2VA
  condition-token pruning paired with a distilled Pika H3 Flex LoRA. This is
  promising for reducing attention cost, but it is not a drop-in replacement
  for the current lipsync graph because it changes the reference-token path.
- [PhotoRoom's MiniMax H3 inference report](https://www.photoroom.com/inside-photoroom/minimax-h3-video-inference-from-30-s-to-2-7-s)
  — documents compiled FP8/AdaLN execution, sparse attention, Ulysses
  multi-GPU sequence parallelism, and parallel VAE/MP4 stages.

Use these as implementation references, not as quality or latency guarantees.
The current next-step order is: stage-profile the persistent worker, audit the
Pika/CodecOPSD Ref2VA path, then test one isolated speed change at a time. Any
candidate must preserve exact audio locking, MelBand conditioning, the fixed
LipForcing mask, native 24 FPS, duration trimming, notebook-parity AlignRestore,
and natural mouth/teeth texture. The production workflow remains unchanged
until a completed A/B proves both speed and quality.

## Known failure boundary

Hemsworth + Discord is a separate failed case at `448x864` input and output,
24 FPS, 107 frames, using the fixed Score Bias 2 + MelBand + LipForcing +
AlignRestore lane. The operator found that the result largely reproduced the
source video's existing mouth movement instead of following the simple Discord
audio. Therefore the failure pattern is not limited to Rap God, difficult
audio, 1080-class resolution, Jude, or RDJ. Treat source/reference dominance as
an unproven diagnostic hypothesis, not a conclusion; `.15` reference strength
is only the custom subtraction coefficient, not a native source-strength knob.

## LipForcing asset provenance

- Mask source: [Lip_Sync_mask](https://github.com/GYUabc123/Lip_Sync_mask),
  revision `3dcc25eb66ed6401f48bfa2c8fe60fce655f55ab`
- Detector source: [InsightFace buffalo_l release](https://github.com/deepinsight/insightface/releases/tag/v0.7)
- Mask conversion: max spatial/temporal, grow spatial 0, grow temporal 0,
  compression auto, CPUExecutionProvider

No SAM3 weights, extra vision encoder, LoRA, acceleration adapter, or second
video/audio VAE is used by the selected production workflow. MelBand is an
audio separator, not an H3 audio VAE.

## Modal volume bootstrap

The bootstrap above is the only Volume-population script needed for the
production assets. The Modal image separately installs the pinned LipForcing
runtime code, which contains the AlignRestore implementation; AlignRestore is
not a separate model file. The script does not store credentials in this repo.

Modal is optional. The inference runner is an API client; it does not build a
Modal image or create a worker. The same runner can call any ComfyUI service
that exposes the required nodes.

## Verification

A completed run must have a finished history entry, downloaded output, and
`run_manifest.json`. The selected manifest must prove:

- `score_bias_enabled=true`
- `bias=2.0` and `time_scale=8.0`
- `postprocess_node=LipForcingNotebookPostprocess`
- `conditioning_audio=MelBandRoFormer vocals`
- `final_audio=original input audio`
- requested frame count and duration

Historical experiments and detailed analysis remain under `docs/`; they are
not required for the production handoff.
