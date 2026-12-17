# Ref2VA LipForcing post-decode compositing parity — 2026-12-17

## Decision

The current `LipForcingNotebookPostprocess` implementation is the correct
notebook-equivalent post-decode blending and `AlignRestore` path for a decoded
Ref2VA frame. It is **not** a new H3 conditioning mechanism and it is **not** a
phoneme-timing fix. The operator selected it as the postprocessing stage for
the fixed Score Bias 2 ordinary-output lane on 2026-12-17.

The postprocessor is an optional visual-preservation layer. It can reduce
decoded face drift, jaw/neck halos, seams, and identity changes outside the
editable mouth region. It cannot make H3 choose better phonemes, repair bad
word timing, or solve the Jude/Rap God failure by itself. If the mouth motion
is wrong at the H3 output, this step preserves or pastes back pixels; it does
not invent the missing motion.

The dense native Ref2VA baseline remains the control/regression lane. A run
using this node must be labeled with its actual Score Bias state. Selected
ordinary output uses `score_bias_enabled=true`, bias `2.0`, time scale `8.0`,
and this node; baseline controls use `score_bias_enabled=false`. Never infer
the mode from a filename.

## What was implemented

The implementation is committed in both the project archive and this
custom-node repository:

- `lipforcing_postprocess.py` in this repository, registered by `nodes.py` as
  `LipForcingNotebookPostprocess`;
- `ComfyUI-LipForcingMask/nodes.py` in the project archive, carrying the same
  implementation for the persistent Modal image;
- `scripts/run_ref2va_persistent_lipforcing_alignrestore.py` for the persistent
  baseline endpoint;
- `scripts/postprocess_ref2va_lipforcing_restore.py` for the standalone
  offline equivalent.

The persistent Modal image loads the node from the existing local checkout at
startup. It uses the already-mounted `/root/LipForcing` assets and does not
download LipForcing runtime files on the Mac or create a new worker.

## Exact post-decode order

For each output frame, the node performs this sequence:

1. Convert the source frame to the same RGB uint8 contract used by the pinned
   LipForcing image processor.
2. Run the pinned `ImageProcessor.affine_transform()` on the source frame. The
   returned affine matrix, aligned source face, and stateful `p_bias` are used
   for that frame sequence.
3. Warp the full-frame H3 decode with that source affine matrix into
   LipForcing's native face crop, then resize that crop to the notebook's
   512x512 aligned working crop. This is the necessary Ref2VA adapter because
   H3 decodes a full frame while the notebook model already emits an aligned
   face crop.
4. Apply the notebook's exact mouth-only equation in aligned crop space:

   ```text
   generated_aligned * (1 - keep_mask)
       + original_aligned * keep_mask
   ```

   The fixed LipForcing mask uses `1 = keep source` and `0 = edit mouth`.
5. Resize the composited 512x512 crop back to the native AlignRestore crop
   geometry. At the 512-resolution configuration used here, that geometry is
   210x280 (`width x height`). The resize is torchvision bicubic with
   antialiasing, matching the notebook's `face_resized` step.
6. Convert the `[0, 1]` crop to `[-1, 1]` and call the pinned
   `AlignRestore.restore_img()` implementation directly.
7. Let `AlignRestore` perform its original inverse affine warp, face-mask
   erosion, area-dependent center erosion, Gaussian blur, and soft alpha blend
   into the original source frame.

The critical 210x280 resize is required. The first implementation passed the
512x512 crop directly to `restore_img()`, which produced a bright horizontal
band across Jude's jaw/neck. That output is invalid and is recorded as
`invalid_postprocess_geometry` in
`runs/ref2va_jude_inputaudio_rapgod_notebook_alignrestore_retry_20261217/`.
The corrected run includes the native-size resize and sampled frames show no
such band:
`runs/ref2va_jude_inputaudio_rapgod_notebook_alignrestore_geometryfix_20261217/`.

## Parity table

| Operation | Notebook | Current Ref2VA postprocessor | Result |
| --- | --- | --- | --- |
| Keep-mask polarity | `1` keeps aligned source; `0` edits mouth | Same fixed mask and polarity | Exact |
| Mouth composite | `generated * (1-mask) + source * mask` | Same equation in aligned 512 crop | Exact |
| Restore crop size | Resize to the per-frame native restore box | Resize to `restorer.face_size` = 210x280 | Exact for the pinned 512 configuration |
| Restore implementation | `AlignRestore.restore_img()` | Direct call to the pinned checkout | Exact |
| Inverse warp | Source affine matrix | Source affine matrix from pinned alignment | Same geometry |
| Boundary treatment | Erosion + center erosion + Gaussian blur + alpha blend | Same upstream function, not a rewrite | Exact |
| H3 input to postprocess | Already-aligned generated face crop | Full-frame H3 decode first warped into that crop | Required adapter, not notebook model parity |
| H3 conditioning | LipForcing masked-video latent | Ref2VA latent/noise-mask graph unchanged | Not ported and intentionally unchanged |

## What this is better at—and what it is not

Compared with the earlier direct `VAEDecode -> CreateVideo` path, this adds a
real source-preservation constraint after decoding:

- generated motion is retained only in the LipForcing mouth edit region;
- original aligned pixels are restored outside that region;
- the face boundary is softened by the original AlignRestore blend;
- VAE receptive-field drift outside the latent edit region is no longer left
  entirely in the final pixels.

That is better for visual cleanliness, identity preservation, and suppression
of face/jaw/neck artifacts. It is not evidence of better lipsync timing. It
may also suppress legitimate jaw motion if the fixed mouth mask does not cover
the motion H3 needs. Therefore visual cleanliness and phoneme accuracy must be
reported separately.

## What is and is not literally 1:1

The blend equation, mask semantics, native crop resize, and final
`AlignRestore` implementation are 1:1 with the pinned notebook path.

The complete pipeline is not bit-for-bit identical for two structural reasons:

1. Ref2VA produces a full-frame decoded image, so the node must first warp it
   into the aligned crop. The notebook's LipForcing model receives an aligned
   crop from its own generation path and does not need this adapter.
2. The current ComfyUI adapter converts the H3 output frame to uint8 before
   the full-frame-to-face warp. The pinned notebook keeps its generated crop
   in float space. This does not change the compositing semantics, but it
   means “algorithmically equivalent” is the accurate claim, not “bitwise
   identical.” A future strict numerical-parity test would need to preserve
   the H3 float tensor through the adapter and compare it against a controlled
   aligned-crop input.

The persistent runs request `CPUExecutionProvider` for InsightFace detection
while the pinned checkout's default detector is CUDA-oriented. The detector
selection, landmark indices, alignment math, mask, and restore code are the
same; provider-level floating-point differences can still move landmarks by a
small amount. This is another reason not to claim bitwise identity.

## Execution evidence

All runs below used the same persistent baseline worker and did not enable
Score Bias:

```text
worker: modal-comfyui-h3-ref2va-persistent-v5
score_bias_enabled: false
checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE: FP16
audio VAE: FP32
attention: dense/default
steps: 25, res_multistep, simple scheduler, seed 424242
LipForcing latent mask: unchanged
audio/reference coupling: .05/.15, blocks 25..49
energy gate: enabled; reference subtraction: steps 0..100
```

The corrected Jude + unclean Rap God run is under
`runs/ref2va_jude_inputaudio_rapgod_notebook_alignrestore_geometryfix_20261217/`.
Its geometry-verified output is 576x1024, 24 fps, 90 frames, 3.75 seconds;
the worker returned 0.25 seconds less than the staged 4.0-second contract, so
the missing tail was not tested.

The two follow-up corrected runs are:

- Jude + `replacement-audio-from-output.m4a`:
  `runs/ref2va_jude_replacement_audio_notebook_alignrestore_20261217/`;
- Jude + cleaned Despacito:
  `runs/ref2va_jude_clean_despacito_notebook_alignrestore_20261217/`.

Both are 576x1024, 24 fps, 107 frames, approximately 4.458 seconds, with
audio and no sampled horizontal restore band. These checks establish that the
geometry bug was fixed. They do **not** establish that the postprocessor
improves phoneme timing relative to direct H3 decode.

## Agent rule

When handing this work to another agent, use this wording:

> The notebook-equivalent postprocessor is an optional pixel-space
> source-preservation and artifact-control layer. Its aligned mouth blend and
> pinned AlignRestore path are algorithmically equivalent to the notebook. It
> does not port LipForcing's trained masked-video conditioning into Ref2VA and
> does not fix H3 audio-to-phoneme timing. Never call it a lipsync fix without
> a matched direct-decode comparison and separate timing evidence.

Do not reuse the invalid pre-resize output. Do not silently enable this node in
the dense baseline control; use the dated runner and manifest so the selected
Score Bias 2 + postprocess lane or baseline control remains explicit.

## 2026-12-17 selected-lane evidence

The selected fixed runner is
`scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py`. Its
completed 17-case batch is
`runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/`; every
manifest proves Score Bias 2 and `LipForcingNotebookPostprocess`. The matched
three-case baseline + postprocess RDJ control is
`runs/ref2va_rdj_baseline_alignrestore_sequential_20261217/`.

The operator's decision is quality-based: Score Bias 2 gives stronger movement
on difficult cases and is close to baseline on easier cases. The postprocessor
is credited with source-pixel preservation and boundary cleanup only; the
observed movement advantage is attributed to Score Bias 2, not to AlignRestore.
