# ComfyUI-H3-LipSync-Lab

Production handoff for the validated MiniMax H3 Ref2VA lipsync workflow.

## Start here

- [Download the final MelBand + Score Bias 2 + AlignRestore API workflow](examples/ref2va_production_score_bias_melband_alignrestore_vhs_graph_template_api.json)
- [Run the production workflow](scripts/run_ref2va_persistent_score_bias_melband_alignrestore.py)

The production flow is VHS source video plus the original input audio. The
workflow sends that audio through MelBand RoFormer for vocal conditioning,
then runs native Ref2VA, the fixed LipForcing mask, Exact Audio Lock, Score
Bias 2, and notebook-parity mouth compositing plus AlignRestore. The runner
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
| KJNodes | [GitHub](https://github.com/kijai/ComfyUI-KJNodes) | 2a64f592a9b27166642527dd42f759bc73431286 |
| MaskVidExperiments | [GitHub](https://github.com/drozbay/MaskVidExperiments) | c32ed8c17e6fe892a174ebf25fe98b1317de97fb |
| Exact Audio Lock | [GitHub](https://github.com/badgids/ComfyUI-H3-ExactAudioLock) | 559196913108ca9bb58abf6f1a3d06be369532e9 |
| LipForcingMask | [GitHub](https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask) | 4ca0b1063c6b045e913d9b2652da4148f1721f8f |
| MelBand RoFormer | [GitHub](https://github.com/kijai/ComfyUI-MelBandRoFormer) | 92c86854e6654f4aacc97484471af95c98ea16d4 |
| LipSync Lab | this repository | pin the handoff commit |

Also install [LipForcing](https://github.com/cvlab-kaist/LipForcing) at
`fc864771eb347ca3ccaaef9c0b583ff6ccc9f184`.

The canonical graph uses these non-core node families:

| Graph nodes | Supplied by |
| --- | --- |
| `VHS_LoadVideo`, `SaveVideo` | VideoHelperSuite |
| `ComfyMathExpression` | ComfyUI built-in math nodes |
| `MVEx_MaskToLatentSpace` | MaskVidExperiments |
| `MiniMaxH3TimedAudio`, `MiniMaxH3ExactAudioLock` | Exact Audio Lock |
| `LipForcingMask` | LipForcingMask |
| `MelBandRoFormerModelLoader`, `MelBandRoFormerSampler` | MelBand RoFormer |
| `MiniMaxH3AudioReferenceCoupling`, `LipForcingNotebookPostprocess`, trace node | LipSync Lab / pinned worker overlay |

The remaining H3, sampler, VAE, latent, and video nodes are supplied by
ComfyUI and the MiniMax H3 runtime. KJNodes is installed by the broad H3 Modal
profile, but the canonical graph does not require a KJNodes class directly.

## Why the LipSync Lab repository is required

The runtime patches only make the official H3 and Exact Audio Lock code
compatible with the project’s mask/timing layout. They do not implement the
project’s lipsync behavior. This repository supplies the production API
workflow, duration-aware runner, Score Bias 2 client contract, audio-role
handling, notebook-parity postprocessing node, and the H3 audio/reference
coupling and trace implementation used by the worker image. Removing it would
leave generic H3 plus compatibility patches, not this lipsync pipeline.

Validated runtime: ComfyUI 0.39.0, Torch 2.10.x, CUDA 13.0, dense/default
attention, FP16 video VAE, FP32 audio VAE, and ffmpeg.

Fixed generation settings: 25 steps, res_multistep/simple, denoise 1.0, seed
424242, 24 FPS, audio/reference coupling 0.05/0.15, blocks 25..49, Score Bias
2.0, time scale 8.0, energy gate enabled, and no LoRA or adapter. MelBand is
conditioning-only; final audio is always the original input audio.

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
