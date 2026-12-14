# Canonical Ref2VA direct-VHS baseline workflow — 2026-12-14

Status: **CURRENT OPERATIONAL WORKFLOW.** Use this loader and wiring for new
H3 Ref2VA graph construction. It is a workflow and canvas decision, not a new
lipsync algorithm and not evidence that VHS improves phoneme accuracy.

## Purpose

The direct-VHS graph gives the three image consumers in the Ref2VA graph one
decoded, target-canvas `IMAGE` batch:

```text
VHS_LoadVideo.IMAGE
  ├─> MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0
  ├─> LipForcingMask.images
  └─> source-preservation VAEEncode.pixels
```

The exact supplied audio stays on the independent audio path:

```text
LoadAudio
  -> MiniMaxH3TimedAudio
  -> MiniMaxH3ExactAudioLock
  -> H3 AV latent / sampler
```

Never connect `VHS_LoadVideo.IMAGE` to `GetVideoComponents.video`. The official
`GetVideoComponents` input is native `VIDEO`; normal `VHS_LoadVideo` returns
`IMAGE`, so that connection fails schema validation before denoising. Also do
not use `VHS_LoadVideoFFmpeg` or `VHS_LoadVideoPath` for this workflow.

## Resolution behavior

Use the normal VideoHelperSuite `VHS_LoadVideo` node. Set its `custom_width`
and `custom_height` to the desired H3 canvas, with both dimensions divisible by
32. The node performs the pixel-space resize while decoding and all three
downstream image branches receive the resized batch. It does not leave one
branch at the untouched source resolution.

VideoHelperSuite's implementation uses its normal OpenCV frame generator and
ComfyUI `common_upscale(..., "lanczos", "center")`. When both custom
dimensions are supplied, it center-fits to the requested rectangle: it scales
the complete frame to cover the rectangle and removes only the excess center
strip required by the aspect-ratio difference. It does not stretch the frame.
If exact full-content preservation is required instead, the older
`ImageScale(crop="disabled")` source-fit graph is the historical alternative;
it is not the canonical direct-VHS graph.

Therefore every new run must record:

- source width/height and requested VHS width/height;
- whether both dimensions are 32-aligned;
- the calculated/observed center crop, if the aspect ratios differ;
- output width/height, frame count, fps, and duration from `ffprobe`.

Examples already verified:

| Source | VHS canvas | Result |
| --- | --- | --- |
| Tom Holland `576x320` | `1248x704` | 4 source pixels removed per horizontal side; no vertical crop |
| RDJ `1920x1080` | `960x544` | 7 source pixels removed per horizontal side; no vertical crop |

The `960x544` choice is the nearest 32-aligned H3 canvas to exact half of the
RDJ source. It is not exact 16:9, so the normal VHS center-fit performs the
small measured horizontal crop. Do not describe it as mathematically exact
aspect preservation.

Do not use the old native-resolution graph and merely change the H3 node's
width/height fields. If the source-preservation latent was encoded from the
untouched video, the sampler still receives the original canvas and the H3
VAE can decode a different grid size than the UI field suggests.

## Fixed production settings

The loader change does not change the accepted baseline:

```text
checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE: minimax_h3_video_vae_fp16.safetensors
audio VAE: minimax_h3_audio_vae_fp32.safetensors
attention: dense/default
steps: 25
sampler: res_multistep
scheduler: simple
denoise: 1.0
seed: 424242
LipForcing latent mask: enabled
MiniMaxH3ExactAudioLock: enabled, overflow_policy=error
MiniMaxH3AudioReferenceCoupling: audio .05, reference .15, blocks 25..49
energy gate: enabled
reference routing: ref_img, subtraction steps 0..100
audio routing: global
LoRA/adapter: none
score/logit bias: absent
```

The accepted baseline remains the quality reference. Direct VHS is only the
canonical way to prepare a requested target canvas. Do not use this workflow
to reopen score bias, resolution sweeps, mask sweeps, backend swaps, VAE
swaps, or other rejected branches.

## Required custom nodes and pinned setup

The one-cell installer is
[`../colab_setup_ref2va_vhs_baseline.py`](../colab_setup_ref2va_vhs_baseline.py).
It assumes the standard Colab locations `/content/ComfyUI` and
`/content/LipForcing`.

It replaces only these managed folders under
`/content/ComfyUI/custom_nodes`; unrelated custom nodes are preserved:

| Component | Revision |
| --- | --- |
| `ComfyUI-VideoHelperSuite` | `775ae691ecbab6a6d09a2c186f95d130cf8a10d3` |
| `ComfyUI-KJNodes` | `2a64f592a9b27166642527dd42f759bc73431286` |
| `MaskVidExperiments` | `c32ed8c17e6fe892a174ebf25fe98b1317de97fb` |
| `ComfyUI-H3-ExactAudioLock` | `559196913108ca9bb58abf6f1a3d06be369532e9` plus the checked-in H3 mask-layout patch |
| `ComfyUI-H3-LipSync-Lab` | `80d7886c7a75838af59340c4a2edd0246feb0300` (contains this setup patch) |
| `ComfyUI-LipForcingMask` | `4ca0b1063c6b045e913d9b2652da4148f1721f8f` |
| external `LipForcing` | `fc864771eb347ca3ccaaef9c0b583ff6ccc9f184` |
| fixed `mask(1).png` repository | `GYUabc123/Lip_Sync_mask`, `3dcc25eb66ed6401f48bfa2c8fe60fce655f55ab` |

The fixed template was verified against the local asset used by the earlier
H3 runs. The upstream PNG and local
`/Users/yuvraj/Desktop/minimax_h3/inspection/lipforcing_mask_test/mask_1.png`
are both `256x256` RGBA files with identical SHA-256:

```text
76f71f29f1d6ba16b77d54cd4b756963cfba3a21a36a47753709b91507c2f61e
```

The visual mask shape is identical: the gray/transparent aligned keep-mask
template with the black mouth region. The local filename differs, but its
bytes are the same. The installer verifies this checksum after copying it to
`/content/LipForcing/weights/mask(1).png`.

The installer also installs the validated Python/Torch stack, downloads only
the four H3 baseline model files from `Comfy-Org/MiniMax-H3`, downloads the
fixed `mask(1).png` from its separate pinned mask repository, and places the
two required `buffalo_l` detector files where LipForcing expects them. The
official LipForcing source checkout does not contain that mask file, so the
separate mask repository is required. The cell does not launch ComfyUI or
queue inference. After the cell finishes, restart only the existing ComfyUI
launcher and verify `/system_stats`, `/queue`, and `/object_info` before an
explicitly authorized render.

The Exact Audio Lock patch is necessary because upstream currently requires a
video noise mask shaped exactly like H3's `[B,24,T,H,W]` latent, while the
working LipForcing/MaskVid path supplies the standard `[T,1,H,W]` mask. The
small patch normalizes `[T,1,H,W]`, `[B,T,H,W]`, and `[B,1,T,H,W]` to the H3
layout, while retaining finite-value and audio-mask validation. It does not
change the model or the accepted coupling behavior.

## Known failed or historical paths

- `VHS_LoadVideo.IMAGE -> GetVideoComponents.video`: wrong tensor type; rejected
  before denoising.
- `VHS_LoadVideoFFmpeg` and `VHS_LoadVideoPath`: not part of the verified path.
- ImageScale source-fit graph: completed historical evidence only; do not use it
  as the default when constructing a new direct-VHS workflow.
- Loading the source at one resolution while leaving reference/mask/VAE branches
  at another: not the canonical graph and can reintroduce hidden canvas drift.
- Changing only a model node's displayed width/height: does not resize the
  source-preservation latent.

The problematic high-resolution quality remains a separate unresolved H3
conditioning-envelope issue. The direct-VHS loader is not claimed to fix it.
