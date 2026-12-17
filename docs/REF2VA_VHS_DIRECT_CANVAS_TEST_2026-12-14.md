# Direct VHS_LoadVideo canvas test — 2026-12-14

Status: **CURRENT OPERATIONAL WORKFLOW.** The completed outputs below retain
historical directory names from the earlier transport, but that transport is
retired. Future ordinary direct-VHS renders must use the fixed Score Bias 2
plus AlignRestore runner. Use the baseline-only path documented in
`REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md` only for controls.

This is the evidence record for the canonical direct VideoHelperSuite loader.
It does not change the native Ref2VA conditioning path or replace the dense
baseline control. The
cross-document audit and higher-resolution decision are in
[`REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`](REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md).

## Proven node semantics

Live `/object_info` on the existing H3 Modal image showed:

- `VHS_LoadVideo` returns `IMAGE`, `INT`, `AUDIO`, `VHS_VIDEOINFO`.
- `VHS_LoadVideoPath` is a separate arbitrary-path node and was not used.
- `VHS_LoadVideoFFmpeg` is a separate FFmpeg node and was not used.
- The official ComfyUI `GetVideoComponents` node accepts native `VIDEO`, not
  the VHS `IMAGE` output.

Therefore the correct direct-VHS graph is:

```text
VHS_LoadVideo.IMAGE
  -> MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0
  -> LipForcingMask.images
  -> source-preservation VAEEncode.pixels
```

The VHS audio output must not replace the exact fitted WAV path. The graph
continues to use `LoadAudio` → `MiniMaxH3TimedAudio` →
`MiniMaxH3ExactAudioLock`.

## Test results

### Tom Holland, 704 canvas

Graph: `runs/ref2va_vhs_tom_holland_despacito_20261214/graph_704_api.json`
VHS canvas: `1248x704`
Result: completed target-only output at the historical path
`runs/ref2va_vhs_tom_holland_despacito_704_20261214/score_bias/target.mp4`.
The directory name is provenance only; do not treat it as a score-bias or
future-run recipe.

The first draft incorrectly wired `VHS_LoadVideo.IMAGE` to
`GetVideoComponents.video`. Live prompt validation rejected that connection
before denoising. The graph was corrected to direct image wiring and then
completed successfully.

### Tom Holland, 288x160 canvas

Graph: `runs/ref2va_vhs_tom_holland_despacito_20261214/graph_288_api.json`
Result: failed before denoising at `LipForcingMask`, frame 90,
`Face not detected`. This is a detector-resolution limit, not a lipsync
quality result. Do not retry this canvas without a separately authorized
detector-safe design.

### RDJ, near-half canvas

Graph: `runs/ref2va_vhs_rdj_despacito_960x544_20261214/graph_960x544_api.json`
Source: `1920x1080`; VHS canvas: `960x544`
Result: completed target-only output at the historical path
`runs/ref2va_vhs_rdj_despacito_960x544_20261214/score_bias/target.mp4`.
The directory name is provenance only; do not treat it as a score-bias or
future-run recipe.

`960x544` is the nearest 32-aligned H3 canvas to exact half. The normal VHS
loader center-fits decoded frames, so its tiny aspect mismatch permits a small
center crop. It must not be described as exact aspect preservation.

## Runtime contract

Reuse the existing H3 Modal path: `modal-comfyui/comfyui.py` image, H3 profile,
`hf-hub-cache-ref2va-lipsync`, `RTX-PRO-6000`, ComfyUI `0.39.0`, Torch
`2.10.0+cu130`, dense/default attention, and the existing runner. VideoHelperSuite
was already installed in the H3 profile; no image modification was needed.

The image is built from Python `3.12`, so the patch-level interpreter is not a
stable contract. The live 2026-12-14 schema smoke reported Python `3.12.6`;
older 2026-12-13 artifacts reported `3.12.10`. Future runs must verify
`/system_stats` rather than assuming either patch version.

The historical runner accepted either native loader input key `file` or VHS
loader input key `video`. That was transport compatibility only, but the
runner itself is retired. Future runs must use a baseline-only transport that
never imports score-bias code, even if the input key is named `video`.

## Source-frame crop verification and preferred status

The normal VHS OpenCV path calls `common_upscale(..., crop="center")` before
Lanczos resize. The exact rounded source-edge crops measured from the actual
source/output dimensions are:

| Case | Source → VHS canvas | Crop per side | Total crop | Vertical crop |
| --- | --- | ---: | ---: | ---: |
| Tom Holland | `576x320 → 1248x704` | 4 px | 8 px | 0 px |
| RDJ | `1920x1080 → 960x544` | 7 px | 14 px | 0 px |

Matched frames at 0, 1, 2, 3, and 4 seconds retain the same subject bounds,
background landmarks, shoulders, and—on RDJ—the original letterbox bars. No
additional crop is visible beyond those calculated horizontal edge trims.
Both outputs remain 107 frames at 24 fps and 4.458333 seconds.

The direct VHS workflow is the canonical operational workflow for this project
whenever a target H3 canvas is chosen. One explicitly resized frame tensor
feeds reference-video conditioning, LipForcing, and source-preservation VAE,
avoiding mixed-resolution branches. Keep both dimensions explicit and
32-aligned, and document the small center-fit crop whenever the requested
canvas aspect differs from the source. This choice is about reliable,
consistent canvas handling; it is not a claim that VHS alone creates better
phoneme accuracy than the older native-reference `ImageScale` graph.

This preference does not change the native conditioning path: the accepted
dense native Ref2VA graph remains the regression reference, while the selected
ordinary-output lane adds fixed Score Bias 2 and AlignRestore. The higher-
resolution limitation and the exact boundary of this VHS result are documented
in [`REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`](REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md).

## Boundary

These results prove execution and wiring, not that direct VHS reference
resizing improves lipsync. Do not turn this into a resolution or loader sweep.
The 768 graph was prepared but intentionally not run after the operator
requested only the normal 704 and lower-resolution checks. Visual comparison
of the completed RDJ VHS result against the accepted native-reference
`ImageScale` half-resolution result is the only sensible next review.
