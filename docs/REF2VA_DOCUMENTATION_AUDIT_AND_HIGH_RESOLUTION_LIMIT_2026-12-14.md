# Ref2VA documentation audit and higher-resolution limit — 2026-12-14

Status: **historical audit and correction record**. The score-bias transport
mentioned in older provenance below is retired and must never be used for a
new render. Current execution is baseline-only; see
`REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md`.

The current loader/setup source of truth is
`REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`. This audit preserves why the
older ImageScale and first incorrect VHS graphs were rejected; it does not
override the current direct-VHS wiring.

This is the cross-document correction record for the 2026-12-14 resolution and
video-loader work. It exists because older handoffs were written before the
operator explicitly authorized the direct `VHS_LoadVideo` test. Older notes
remain useful provenance, but their earlier “do not run VHS” decision is
superseded only for that narrow test.

## Current decisions

There are three separate decisions, and they must not be collapsed into one:

1. **Production quality default:** keep the accepted dense native Ref2VA graph
   unchanged. This remains the regression reference and is not replaced by a
   loader choice.
2. **Target-canvas operating workflow:** use the direct `VHS_LoadVideo` graph
   for new target-canvas H3 graphs, including lower-resolution requests. Its
   one target-canvas `IMAGE` feeds the reference-video, LipForcing, and
   source-preservation VAE branches. This is a canvas and branch-consistency
   preference, not proof of better phoneme accuracy.
3. **Higher-resolution quality:** current Ref2VA can execute at a native
   near-1080 canvas, but the evidence does not establish a single fixable
   1080-specific bug. The problematic high-resolution Despacito output remains
   rejected on visual quality; no additional resolution/loader sweep is
   justified.

The direct VHS result therefore does **not** mean “VHS fixes high-resolution
lipsync,” and the high-resolution rejection does **not** mean “H3 cannot
generate high-resolution video.” Both stronger claims are unsupported.

## Documentation inconsistencies found and corrected

### 1. “Do not run VHS” versus the completed direct VHS test

The earlier native-canvas audit was written before the operator authorized a
separate loader experiment and said not to run a VHS A/B. That is a historical
decision, not the final state of the project. The later operator-authorized
test did run normal `VHS_LoadVideo` on Tom Holland and RDJ.

Correct interpretation:

- the old prohibition still applies to unrequested loader/resolution sweeps;
- it is superseded for the single completed direct-VHS wiring test;
- the direct-VHS graph is now the canonical operational graph for new
  target-canvas construction;
- the accepted native Ref2VA quality baseline remains unchanged.

### 2. “VHS uses FFmpeg and may crop” versus the executed node

The executed node was normal `VHS_LoadVideo`, not `VHS_LoadVideoFFmpeg` and
not `VHS_LoadVideoPath`. The local implementation uses the normal OpenCV frame
generator and calls ComfyUI `common_upscale` with `crop="center"` before its
Lanczos resize. The FFmpeg-specific behavior must not be attributed to this
run.

The resulting measured center crops were small and horizontal only:

| Case | Source → VHS canvas | Crop per side | Top/bottom crop |
| --- | --- | ---: | ---: |
| Tom Holland | `576x320 → 1248x704` | 4 source pixels | 0 |
| RDJ | `1920x1080 → 960x544` | 7 source pixels | 0 |

Matched-frame review at 0, 1, 2, 3, and 4 seconds retained the same subject
bounds, shoulders, background landmarks, and RDJ letterbox bars. The videos
were not silently stretched in the normal VHS path; their small aspect mismatch
was handled by center-fit cropping.

### 3. “No crop” versus “full-content resize”

The older RDJ `ImageScale(crop="disabled")` source-fit graph and the direct VHS
graph have different geometry contracts:

- `ImageScale(crop="disabled")` maps the complete source tensor directly to
  `960x544`; it keeps all pixels but makes the canvas about `0.74%` taller than
  exact half-height (`960x540`).
- normal `VHS_LoadVideo` center-fits the decoded frames and removes the small
  horizontal edge strips listed above.

Both are valid, but they are not interchangeable claims. “No source pixels
removed” applies to the `ImageScale(crop="disabled")` graph, not to direct
VHS. “Preferred VHS” means consistent target-canvas inputs, not zero crop.

### 4. Python version wording

The Modal image is built from Python `3.12`, not from a stable patch-level
runtime contract. Older 2026-12-13 artifacts reported Python `3.12.10`; the
live 2026-12-14 direct-VHS schema smoke and runs reported Python `3.12.6`.
Future instructions now say **Python 3.12.x and verify `/system_stats` per
run**. Historical run records retain the exact version observed in those
runs; they are not a promise that every later worker reports the same patch
version.

### 5. Neutral-control wording

Neutral controls are required for a new causal or behavior-changing claim, not
for every routine output the operator wants to review. The direct VHS outputs
were operator-requested target-only renders. An incidental Tom neutral file
exists for provenance, but it was not requested, reviewed, or used as a
decision arm. No quality claim about direct VHS depends on it.

## Exact direct-VHS implementation contract

Live `/object_info` on the existing H3 Modal image showed:

- `VHS_LoadVideo` outputs `IMAGE`, frame count, audio, and `VHS_VIDEOINFO`;
- `VHS_LoadVideoPath` is a different node and was not used;
- `VHS_LoadVideoFFmpeg` is a different node and was not used;
- official `GetVideoComponents` accepts native `VIDEO`, not VHS `IMAGE`.

The only valid direct wiring tested was:

```text
VHS_LoadVideo.IMAGE
  -> MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0
  -> LipForcingMask.images
  -> source-preservation VAEEncode.pixels
```

The VHS embedded audio output stayed disconnected. The exact fitted external
WAV remained the controlled path:

```text
LoadAudio -> MiniMaxH3TimedAudio -> MiniMaxH3ExactAudioLock
```

The first graph draft connected VHS `IMAGE` to `GetVideoComponents.video` and
was rejected by live prompt validation before denoising. That was a graph-type
error, not an inference failure. The corrected graph removed
`GetVideoComponents`, source `ImageScale`, and mask-resize nodes from the
direct-all-branches test. The existing H3 profile already contained
VideoHelperSuite; no new image, CUDA stack, or plugin installation was needed.

Older provenance described a transport-only change in which the retired
score-bias controller accepted the VHS source input key `video` as well as the
native loader key `file`, with an identity implementation intended to leave
attention unchanged. That controller is not an approved baseline transport.
The artifact directory name is historical transport provenance and must not be
used to classify or launch future runs. A future baseline run must use a
baseline-only transport that never imports the score-bias implementation.

## Completed direct-VHS evidence

### Tom Holland

- source: `576x320`, 24 fps, 107 frames;
- cleaned Despacito-after-3s WAV, PCM16 mono, 32 kHz, fitted to the H3
  timeline;
- `1248x704` target completed with prompt
  `6fca21f7-9d23-4ca3-89cd-73995953617a`;
- `288x160` target failed before denoising at LipForcing frame 90 with
  `Face not detected`; no video was produced;
- `1376x768` graph was prepared but intentionally not run;
- run record: `docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md` and local
  `runs/ref2va_vhs_tom_holland_despacito_20261214/`.

The 288-pixel failure is a detector-resolution limit for that source/canvas,
not evidence about H3 lipsync quality. It does not authorize changing the
checkpoint, mask, sampler, or detector path.

### RDJ

- source: `1920x1080`, 24 fps, 107 frames;
- cleaned Despacito-after-3s WAV, PCM16 mono, 32 kHz, fitted to the H3
  timeline;
- `960x544` target completed with prompt
  `7203730d-1a40-4dfa-9454-39533f684df1`;
- output: `runs/ref2va_vhs_rdj_despacito_960x544_20261214/score_bias/target.mp4`;
- `ffprobe`: `960x544`, 24 fps, 107 frames, 4.458333 seconds.

The operator’s visual review found the lower-resolution RDJ result better than
the earlier problematic higher-resolution Despacito result. This is a
case-specific visual result, not a general resolution metric or a proof that
VHS improves lipsync.

## What is actually wrong at higher resolution

### Confirmed observations

1. A direct untouched-source-to-VAE path produced a `1920x1072` output from a
   `1920x1080` source. The H3 VAE/grid preparation removed 8 vertical pixels.
   That explains the dimension mismatch; it does not explain the whole
   lipsync-quality regression.
2. A separate native `1920x1088` RDJ + cleaned Rap God run completed with the
   fixed dense Ref2VA path. It proves current H3 can execute a near-native
   high-resolution canvas and decode a valid video. It did not establish
   quality parity with the accepted lower-resolution path.
3. The high-resolution and lower-resolution runs used the same RTX PRO 6000
   environment and dense PyTorch attention. No resolution-triggered backend
   switch or hard execution incapacity was observed.
4. For the same 107-frame RDJ contract, increasing the target canvas changes
   the target-video row population while audio clocks remain fixed. The local
   row audit reports:

| Target canvas | Target-video rows | Full packed sequence |
| --- | ---: | ---: |
| `1248x704` | 27,456 | 62,281 |
| `1376x768` | 33,024 | 67,849 |
| `1920x1088` | 65,280 | 100,105 |

The target-audio group remains 356 packed rows and guide audio remains 320
rows. At `1920x1088` versus `1248x704`, target-video rows are 2.38× larger,
the full sequence is 1.61× larger, and the rough quadratic score-work proxy is
about 2.58× larger. These are architectural pressure indicators, not
lipsync-quality scores.

### What is not proven

The evidence does **not** identify one exact high-resolution bug. In
particular, it does not prove that the quality loss is caused by:

- native audio keys becoming under-selected;
- a particular attention head or score distribution;
- later-block overwrite;
- VAE color/brightness transfer;
- CUDA, Torch, or attention-kernel failure;
- the 8-pixel VAE crop alone;
- VHS versus the native loader;
- or a missing resolution-specific checkpoint path.

The available output-neutral traces did not capture a valid high-resolution
versus lower-resolution native rotated-Q/K attention measurement on the actual
editable mouth rows. Without that measurement, assigning the regression to a
single tensor mechanism would be speculation. The official H3 documentation’s
768p H3-Base path and separate H3-Regenerate-2K path are strong evidence of a
trained operating-envelope distinction, but they are not proof of a software
defect in this Ref2VA graph.

### Practical conclusion

The high-resolution problem is best described as a **quality-envelope and
conditioning problem with a separate latent-grid dimension issue**, not as a
confirmed single bug. The current-weight Ref2VA graph is technically capable
of producing near-native frames, but current evidence is strongest for the
lower/medium `960x544` through `1376x768` class, not for the native
`1920x1088` class. A 1080/2K-quality result should use the model’s separate
regeneration path or a checkpoint/adapter trained for that canvas, not
repeated loader or strength experiments on the current Ref2VA weights.

## Future-agent stop rule

For routine lower-resolution output, use the existing direct-VHS graph, keep
both dimensions explicit and 32-aligned, record the normal center-fit crop,
and keep the exact external WAV path. For the accepted quality reference, keep
the dense native Ref2VA graph unchanged.

Do not spend GPU credits on more high-resolution loader/resolution sweeps. A
new high-resolution diagnostic would be justified only by a new, explicit
hypothesis with a native Q/K/V trace and a paired quality protocol. A new
quality path would require a trained/matching checkpoint, adapter, or official
H3 regeneration path. Otherwise the current-weight Ref2VA path is near its
practical limit at high resolution.

## Source records

- [`REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`](REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md)
- [`REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md`](REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md)
- local `runs/ref2va_resolution_native_canvas_audit_20261214/README.md`
- local `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/README.md`
- local `runs/ref2va_vhs_tom_holland_despacito_20261214/README.md`
- local `runs/ref2va_vhs_rdj_despacito_960x544_20261214/README.md`
