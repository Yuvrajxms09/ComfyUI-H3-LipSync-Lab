# Ref2VA output-canvas test — Tom Holland smoke and RDJ half-resolution

Status: **Historical ImageScale source-fit test; Tom smoke stopped before denoising; RDJ target completed successfully**

This is historical evidence only. The score-bias transport mentioned below is
retired and must not be reused for a new resolution or loader run. Any future
authorized ordinary render must use the fixed Score Bias 2 plus AlignRestore
runner; use the dense baseline only through its baseline-control transport.

This document records the earlier built-in `ImageScale` source-fit graph. It
is not the later direct `VHS_LoadVideo` graph. The direct VHS graph is now the
preferred operational lower-resolution workflow because it supplies one
target-canvas `IMAGE` to the reference, LipForcing, and source-VAE branches;
its crop and loader semantics are recorded in
[`REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`](REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md).
The dense native Ref2VA graph remains the control/regression reference; the
current ordinary-output selection is Score Bias 2 plus AlignRestore.

This document records the one narrow resolution experiment reopened by the
operator on 2026-12-14. It does not reopen the closed score, gate, routing,
reference, residual, sampler, VAE, LoRA, transcript, or backend branches.

## Question

Can the native Ref2VA workflow generate a genuinely smaller video when the
source-preservation latent and LipForcing mask are prepared at the requested
H3 canvas, rather than merely changing the width/height fields of
`MiniMaxH3ReferenceToVideo` while feeding the sampler a VAE latent encoded from
the untouched source video?

## Pre-run hypothesis

If the source frame tensor is resized to the requested H3 canvas before both
`VAEEncode` and `LipForcingMask`, the sampler should receive a video latent at
that canvas and the decoded MP4 should have the requested dimensions. The
audio clock, native Ref2VA conditioning, identity reference, LipForcing mask
semantics, and accepted coupling remain unchanged. The test passes only if the
smaller output also retains recognizable identity and event-localized mouth
motion without broad neutral motion or obvious lip/teeth texture damage.

The single changed behavior is the source-preservation/mask branch:

```text
GetVideoComponents(native source)
  -> ImageScale(288x160, lanczos, crop disabled)
  -> VAEEncode -> SetLatentNoiseMask -> LTXVConcatAVLatent
  -> ExactAudioLock -> native Ref2VA sampler

Native source -> LipForcingMask -> ResizeImageMaskNode(288x160, nearest-exact)
  -> MVEx_MaskToLatentSpace.
```

The native reference-video input remains the original source frame batch. It is
conditioning for `MiniMaxH3ReferenceToVideo`; it is not the sampler's video
latent. This keeps the experiment focused on the source-preservation canvas
instead of changing reference identity conditioning at the same time.

## Why the previous direct width/height attempt was insufficient

The RDJ graph set `MiniMaxH3ReferenceToVideo` width/height to `960x544`, but
the sampler's video latent came from:

```text
LoadVideo(1920x1080)
-> GetVideoComponents
-> VAEEncode
-> SetLatentNoiseMask
-> LTXVConcatAVLatent
-> Sampler
```

`SetLatentNoiseMask` copies the latent dictionary and attaches `noise_mask`; it
does not resize `samples`. `LTXVConcatAVLatent` preserves the supplied
`video_samples` and only fits the audio stream. The H3 VAE then crops pixel
dimensions to multiples of its 16x spatial compression. That is why the actual
decoded output was `1920x1072`, not `960x544`.

## Official ComfyUI evidence

The local official ComfyUI v0.39.0 checkout is the source of truth for this
test:

- `ComfyUI/nodes.py:1892-1922` implements `ImageScale` and returns a resized
  `IMAGE` tensor. `ImageScale` is registered as a built-in node.
- `ComfyUI/nodes.py:1567-1579` implements `SetLatentNoiseMask`; it changes only
  the latent dictionary's `noise_mask` field.
- `ComfyUI/comfy_extras/nodes_lt.py:949-975` implements
  `LTXVConcatAVLatent`; it preserves the input video samples and fits/swaps
  the audio stream.
- `ComfyUI/comfy/sd.py:1090-1096` defines the H3 video VAE as 24 channels with
  16x spatial compression.
- `ComfyUI/comfy/sd.py:1257-1266` crops VAE input dimensions to the spatial
  compression grid.
- `ComfyUI/comfy_extras/nodes_minimax_h3.py:472-520` is the official H3 Fun
  control path. It derives pixel dimensions from the target latent shape,
  resizes control/source frames, VAE-encodes them, and checks the resulting
  tensor shape. This confirms that shape-aware lower-resolution H3 processing
  is a supported implementation pattern.

The production graph does not use the Fun ControlNet path, so this test uses
the smallest equivalent change in the existing accepted graph: an explicit
`ImageScale` before the existing VAE/mask nodes.

## Aspect-ratio and crop audit

The completed RDJ workflow preserves the full source frame; it does not crop
the source video to create the `960x544` output. The committed graph proves
this in both image branches:

- `resolution_source_frames` is the built-in ComfyUI `ImageScale` with
  `upscale_method=lanczos`, `width=960`, `height=544`, and `crop=disabled`.
  Its input is the complete `1920x1080` `GetVideoComponents` frame batch.
- `resolution_lip_mask_image_scaled` uses the built-in `ImageScale` with
  `upscale_method=nearest-exact`, `width=960`, `height=544`, and
  `crop=disabled`. It resizes the native-resolution detector mask; it does not
  change which source pixels are selected for the video.
- `trace_source_video_latent` VAE-encodes `resolution_source_frames`, so the
  sampler receives a genuinely lower-resolution video latent. This is not a
  high-resolution render that was resized after decoding.
- `lipforcing_mask` still consumes the native source frames for reliable face
  alignment. The native `ref_video_0` branch also remains the original source
  batch for identity/reference conditioning. Neither fact causes a crop of the
  output branch.

There is one precise caveat: `960x544` is not an exact 16:9 canvas. Exact half
of `1920x1080` is `960x540`, but `540` is not divisible by 32. The selected
`544` height is the next 32-aligned height. Therefore the graph maps the full
`1920x1080` image to `960x544` with a small uniform vertical stretch:

```text
source aspect       = 1920 / 1080 = 1.7777778
output aspect       = 960 / 544   = 1.7647059
height vs exact half = 544 / 540   = 1.0074074  (~0.74% taller)
```

This is full-content preservation with a negligible grid-constrained aspect
adjustment, not a smaller crop. The graph does not claim mathematically exact
aspect preservation. A future graph must choose explicitly between this tiny
stretch, an explicit letterbox/pad strategy, or an explicit crop; it must not
silently change that policy.

The local official implementation supports this conclusion. `ComfyUI/nodes.py`
defines `ImageScale` with `crop` values `disabled` and `center`, and passes the
chosen value to `comfy.utils.common_upscale`. In
`ComfyUI/comfy/utils.py:1140-1166`, only `crop == "center"` narrows the input
tensor before interpolation; every other value leaves the full tensor intact
and interpolates it directly to `(height, width)`. The executed graph uses
`disabled`.

The older native-resolution path is a different issue. Its `1920x1080` input
went into the H3 VAE without an explicit pixel-space resize, and the VAE
cropped the spatial dimensions to its compression grid, yielding the observed
`1920x1072` decode. In the new path, `960` and `544` are already valid for the
H3 spatial grid, so the VAE does not introduce another spatial crop after the
explicit resize. The old `1920x1072` behavior must not be attributed to the
new `960x544` workflow.

### Geometry evidence from completed outputs

The source used by the completed RDJ half-resolution run is `1920x1080`, 24
fps, 107 frames. Both completed half-resolution outputs were verified with
`ffprobe` as `960x544`, 24 fps, 107 frames, and 4.458333 seconds:

- cleaned Despacito after the 3-second offset:
  `runs/ref2va_resolution_rdj_halfres_20261214/deployed_existing_function/target.mp4`
- cleaned Rap God:
  `runs/ref2va_resolution_rdj_halfres_rapgod_20261214/deployed_existing_function/target.mp4`

The equal frame count and duration confirm that this workflow changes the
spatial canvas only. The `960x544` result is therefore a real lower-resolution
H3 render with the whole source image retained, subject only to the documented
`544`-versus-`540` grid adjustment.

### First smoke result and correction

The first target smoke used the resized frames as the direct input to
`LipForcingMask`. The existing deployed runtime completed startup and schema
checks, then failed before denoising at source frame 90:

```text
LipForcing face alignment failed at source frame 90: Face not detected
```

This is an implementation failure, not a quality result. The correction keeps
face alignment at the native `576x320` source resolution and resizes only the
returned `MASK` to `288x160`. Official ComfyUI v0.39.0 provides
`ResizeImageMaskNode`, a dynamic IMAGE/MASK node; its source is
`ComfyUI/comfy_extras/nodes_post_processing.py:434-540`. The corrected graph
uses its exact-dimension mode with `nearest-exact` interpolation so mask
membership is not softened before `MVEx_MaskToLatentSpace`.

The operator then stopped the Tom Holland branch and moved the same question to
the higher-quality RDJ source. The RDJ workflow keeps face alignment on the
native source frames, resizes the source-preservation branch before VAE
encoding, and uses the official `MaskToImage` / `ImageScale` / `ImageToMask`
path to resize the resulting mask to the target canvas:

[`examples/ref2va_rdj_halfres_source_fit_api.json`](../examples/ref2va_rdj_halfres_source_fit_api.json)

This native-detector arrangement is why the RDJ run can use a true `960x544`
output without asking the face detector to operate on the smaller canvas.

## Completed RDJ result

The exact RDJ run is recorded locally under
`runs/ref2va_resolution_rdj_halfres_20261214/deployed_existing_function/`.
It used the existing deployed function `fu-EQPoaxiarPJVdinzaI7eY3` in app
`ap-uuYMGbTZlxjjhnc2Sue7k8`, not a new image or a new worker profile. Live
startup, queue, and object-schema checks completed before submission. The
completed history prompt id was `97072dae-c201-4ade-8534-9ab39616f032`.

It used the correct RDJ source and the cleaned Despacito vocal beginning at
3 seconds. `ffprobe` confirmed the generated MP4 is H.264 `960x544`, 24 fps,
107 frames, 4.458333 seconds, with the expected 32-kHz soundtrack. The exact
WAV event frames were `10, 18, 43, 59, 76`; event sheets are under
`event_sheets/`. The operator assessed the `960x544` output as better than the
higher-resolution RDJ Despacito output. Record this as a positive visual
reference for the new workflow, not as a general resolution sweep or a
phoneme score.

The RDJ run was target-only because the operator requested the output after
stopping the Tom Holland attempt; no neutral-control claim is attached to it.

The same workflow was then run on the cleaned Rap God vocal with the RDJ
source, again at `960x544`. Completed history prompt id:
`931b2782-50ca-4126-8ff2-a583f6a1cb13`. `ffprobe` confirmed H.264 `960x544`,
24 fps, 107 frames, 4.458333 seconds. The cleaned vocal was fitted from its
shorter source by adding trailing silence only to the exact 4.450-second H3
audio contract. No deeper quality verdict was recorded for this second target
because the operator requested the output and not another assessment.

## Modal execution record

The successful runs used the already deployed `h3-native-audio-key-bias-check`
function `fu-EQPoaxiarPJVdinzaI7eY3` in app
`ap-uuYMGbTZlxjjhnc2Sue7k8`, with Volume `hf-hub-cache-ref2va-lipsync`,
RTX-PRO-6000, ComfyUI 0.39.0, and Torch 2.10.0+cu130. The existing transport
was used only to submit the API graph and download the completed history output;
the injected score-bias implementation was an explicit no-op.

Do not use the system Python for this runner: it lacks the repository's Modal
and FastAPI dependencies. Do not launch the local `modal run` image definition
without the pinned profile: its default is ComfyUI latest and it attempted a
different Torch/CUDA stack and a broad plugin rebuild. Those attempts were
stopped before GPU inference. Future Ref2VA runs must reuse the deployed pinned
function or an explicitly verified equivalent with live schema proof.

## Fixed source, audio, and model contract

- Source: `tom_holland_576x320_107f.mp4`, 576x320, 24 fps, 107 frames,
  4.458008 seconds.
- Speech audio: `tom_cruise_4p45s_32k_mono.wav`, PCM16 mono, 32 kHz,
  4.450000 seconds. This is the existing normal-speech Tom Holland/Tom Cruise
  pair, not a singing case.
- Requested generated canvas: `288x160`, exactly half of the source and both
  dimensions valid for the H3 16x VAE grid and the project 32-aligned canvas
  convention.
- Checkpoint: `minimax_h3_ref2va_pruned_int8_convrot.safetensors`.
- Video VAE: `minimax_h3_video_vae_fp16.safetensors`.
- Audio VAE: `minimax_h3_audio_vae_fp32.safetensors`.
- Attention: dense/default.
- Sampling: 25 steps, `res_multistep`, `simple`, denoise 1.0, seed 424242.
- LipForcing and exact audio lock remain enabled.
- Coupling remains audio `.05`, reference `.15`, blocks `25..49`, normalized
  residuals, energy gate enabled, reference subtraction steps `0..100`.
- No LoRA, score bias, audio cleanup, prompt change, or checkpoint change.

The pre-run plan called for target and same-seed neutral arms because this was
designed as a behavior-changing graph test. The operator then explicitly
requested target-only output after stopping the Tom Holland attempt. The
completed RDJ result therefore has no neutral-control quality claim attached;
routine target renders do not require a neutral pass.

## Workflow artifact

The portable Tom Holland API graph is:

[`examples/ref2va_tom_holland_halfres_source_fit_api.json`](../examples/ref2va_tom_holland_halfres_source_fit_api.json)

Compared with the accepted Tom Holland graph, it adds one built-in
`ImageScale` node and changes only the two canvas values plus the two source
preservation/mask inputs. The historical score-bias Modal transport was run
with an explicit no-op implementation so its diagnostic hook was intended not
to change attention output during this resolution test. That transport is
retired and this record does not authorize reusing it.

The executed RDJ API graph is:

[`examples/ref2va_rdj_halfres_source_fit_api.json`](../examples/ref2va_rdj_halfres_source_fit_api.json)

It uses the same accepted model path and adds only the source-canvas
`ImageScale` plus native-mask conversion nodes described above.

## Acceptance and failure gates

Pass requires all of the following:

1. Live Modal `/system_stats`, `/queue`, and `/object_info` checks complete;
2. the requested target history completes and downloads successfully; a
   neutral history is required only when the run is making a causal or
   behavior-changing claim;
3. the target MP4 is actually the requested canvas, 24 fps, and the expected
   frame count;
4. target retains identity/framing and has mouth changes localized to the
   supplied speech events;
5. neutral remains close to source and does not develop the same broad mouth
   motion;
6. upper-face/background drift and mouth texture remain acceptable.

Failure of the graph to produce `288x160`, or a mismatch between the resized
latent and mask shapes, is an implementation failure. Correct dimensions with
generic motion, identity loss, or damaged mouth texture is a quality rejection.

The Tom Holland history and the RDJ history, output paths, ffprobe results,
event sheets, and visual verdict are recorded above. The RDJ result does not
authorize a resolution sweep; it is one successful `960x544` target render.
The later direct-VHS result at the same canvas is a separate workflow and is
recorded in `REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`.
