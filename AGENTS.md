# Agent instructions for ComfyUI-H3-LipSync-Lab

Read these before changing the H3 lipsync node or proposing a render. A fresh
chat must start with the first document; it is the current operational
handoff, not a research prompt:

1. `docs/REF2VA_FRESH_CHAT_HANDOFF_2026-12-14.md`
2. `docs/REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md`
3. `docs/REF2VA_FRESH_CHAT_START_HERE_2026-12-14.md`
4. `README.md`
5. `docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md`
6. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`
7. `docs/MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`
8. `docs/REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`
9. `docs/REF2VA_FINAL_BASELINE_MODAL_RUNBOOK_2026-12-13.md`
10. `docs/REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md`
11. `docs/REF2VA_SINGING_AUDIO_CASE_CATALOG_2026-12-13.md`
12. `docs/REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md` (historical only)
13. `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`
14. `docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`
15. `docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`
16. `docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`

## Current decision — baseline only

The accepted dense native Ref2VA baseline is the only permitted current-weight
production path. The native time-local score/logit bias is permanently closed
and rejected. Do not invoke the score-bias runner, set score-bias environment
variables, import a score-bias implementation, or add a score/logit bias to a
graph. The dated score-bias documents and artifacts are historical evidence
only; they are not a runner recipe or baseline reference. Read
`docs/REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md` for the hard execution lock.

The current-weight MiniMax H3 Ref2VA lipsync heuristic investigation is closed.
The authorized cross-video selection test is complete for four usable pairs and
is recorded in
`runs/ref2va_score_bias_selection_20261213/README.md`. It compared the accepted
baseline with the already-defined fixed score-bias arm; it was not a sweep or a
new heuristic search. The score-bias arm did not produce a repeatable
event-localized lipsync improvement and is rejected as a production
replacement. Keep the dense accepted Ref2VA workflow as the production
default. The older RDJ native 960x544 selection attempt timed out before
output. Both the historical ImageScale source-fit 960x544 workflow and the
later direct-VHS 960x544 workflow completed; direct VHS is now the canonical
operational loader for new target-canvas graphs, including lower-resolution
renders. Use source/native dimensions through the same direct-VHS wiring when
the native canvas is desired. Neither loader result by itself proves a
lipsync-quality improvement. The separate mild color/brightness shift
is historical and explicitly out of scope for current lipsync work. Do not
spend Modal or engineering time on color correction, retagging, luma
calibration, VAE display changes, or player metadata unless the operator
explicitly reopens that task.
The completed cross-video selection did not reproduce a score-bias improvement:
Hemsworth was effectively tied, Titanic was effectively tied, and the two Tom
Holland singing/rap cases favored the baseline because score-bias changes were
broader rather than event-localized. It is not a global replacement. The RDJ
branch in that 2026-12-13 selection matrix timed out before output and is not a
quality result; the separate 2026-12-14 direct-VHS RDJ render completed. The
transcript-related branch is also closed. The manually timestamped V4-style
prompt probe was completed using the correct transcript for the exact input
audio and rejected because it did not improve lipsync and added generic
motion/regression risk. No new transcript render is authorized; do not reopen
the branch. See
`docs/REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`.
Do not promote or repeat that output.

### Baseline-only comparison lock — 2026-12-15

All future visual, audio-event, resolution, and winner comparisons must use
only completed outputs whose saved manifest proves native baseline behavior:
`score_bias_enabled=false`, `bias=0.0`, `time_scale=0.0`, identity/no-op
implementation, and `baseline_target` only. Compare those outputs against the
source video and exact supplied WAV as needed.

Never compare an active score-bias output against a baseline, include it in a
winner decision, or use it as evidence of a resolution or lipsync result.
Exclude manifests with `score_bias_enabled=true`, nonzero bias/time scale,
`score_bias_target`, multi-arm selection, or ambiguous provenance. The old
score-bias comparison script and selection directories are archival only and
must not be run. If a requested case has no verified baseline output, report
that the baseline comparison is unavailable; do not substitute the score-bias
artifact.

The singing/rap inputs are catalogued separately in the workspace run package
and are not ordinary-speech acceptance evidence. Before testing one, read the
singing/rap catalog and normalize the source/audio contract explicitly. For a
routine user-requested target render, run only the target arm; do not spend a
second GPU pass on a neutral control. Use the accepted dense baseline only.
There is no active score-bias mode. The historical five-pair
baseline/score-bias matrix is closed and must never be rerun. The only retained
transport exception is the checked-in historical no-op scheduler contract for
already-validated baseline behavior; it requires the identity implementation,
`baseline_target` only, and the pre-image hard gate documented below.

### Explicit runner exception recorded 2026-12-15

For the operator-authorized RDJ full-canvas batch, the proven working
transport was used with the score-bias operation disabled: `h3_score_bias_check.py`
plus `score_bias_identity.py`, `baseline_target` only, and saved values
`score_bias_enabled=false`, `bias=0.0`, and `time_scale=0.0`. This is labelled
**native baseline behavior — historical no-op transport**. It is not an active
score-bias result. The clean `h3_ref2va_baseline.py` runner was removed after
failing at first denoise with CUDA `invalid argument` and producing no MP4;
do not recreate or substitute it.

The completed batch ran Rap God 25 steps, cleaned Despacito 25 steps, then in
a separate Modal app cleaned Despacito 30 steps followed by 35 steps. The
first 30-step container exited 143 without an output; the retry completed both
using fresh roots and explicit long-runtime settings. Full paths, validation,
and the exact scripts are recorded in
`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`.

This is an explicit operator exception to the default score-bias lock, not a
reopening of score-bias research. Use this transport only when the operator
explicitly asks for this proven baseline-behavior path; keep the bias disabled
and require completed history plus downloaded MP4.

## Audio preprocessing finding — 2026-12-13

Read `docs/REF2VA_MELBAND_AUDIO_PREPROCESSING_2026-12-13.md` before using
MelBandRoFormer. It is a separate audio-only preprocessing job, never a node
inside the native H3 graph. The cleaned-vocal baseline was visibly better than
raw audio on Tom Holland + Rap God: mouth closures and aperture transitions
were cleaner without identity or texture regression. Hemsworth + DemoDay15 was
also completed with cleaned audio, but the matched-frame review was a near-tie.
Therefore the established claim is **confirmed benefit for the Rap God case and
a qualified music/rap hypothesis**, not “MelBand always improves lipsync.”

When testing a new music/rap case, retain the raw baseline, run the standalone
MelBand job once, convert its 44.1 kHz stereo result to mono PCM16 32 kHz, and
trim after resampling to the exact H3 timeline. For a 4.45-second graph this is
142,400 samples. Preserve the start; only trailing padding is allowed. Keep
the H3 graph, checkpoint, VAE, sampler, mask, seed, and coupling unchanged.
Do not add MelBand nodes to the production workflow, run score-bias sweeps, or
claim an improvement from audio cleanup without a direct raw-versus-cleaned
review.

The validated Modal contract is fixed at Volume
`hf-hub-cache-ref2va-lipsync`, GPU `RTX-PRO-6000`, ComfyUI `0.39.0`, Python
`3.12.x`, Torch `2.10.0+cu130`, and dense/default attention. Historical
2026-12-13 artifacts report Python `3.12.10`; the live 2026-12-14 direct-VHS
schema smoke reported `3.12.6`. Treat the patch version as runtime evidence,
not a stable image contract, and verify `/system_stats` before every
explicitly authorized run. The correct
Hemsworth source is `hemsworth_448x864_107f.mp4` at 448x864, 107 frames; never
substitute the raw 462x868 source or the 576x320 derivative. Do not restart a
Modal worker or create a fresh CUDA image to work around a mismatch. Require
live `/system_stats`, `/queue`, and `/object_info` proof before any explicitly
authorized future run.

For any explicitly authorized paired run, the prepared audio and source-video
timeline must have matching effective durations. Trim overlong audio at the H3 boundary;
pad short audio only with trailing silence; never time-stretch, loop, or send a
longer original file through Exact Audio Lock. Record each fitted-audio hash.

Do not start Modal, Colab, Chrome, or another GPU render for current-weight
score-bias, reference-key competition, energy-gate, routing, residual,
strength, block, time-scale, sampler, VAE, LoRA, crop, resolution, mask, or
backend variants. The historical cross-video baseline-vs-score-bias selection
test is closed and is not an exception. Do not infer a new mechanism from a
plausible frame, filename, tensor shape, equal file size, or aggregate MAE.

Do not run a timestamped-transcript experiment, alternate prompt format,
transcript sweep, ASR variant, timestamp precision variant, or segmentation
variant. The transcript-related branch is closed after the rejected V4-style
probe; reopening requires an explicit scope change involving new learned
conditioning or a new model path.

## Operator-authorized resolution exception — 2026-12-14

The operator reopened one narrow resolution question: can the accepted Ref2VA
workflow produce a true lower-resolution H3 canvas without silently relying on
the untouched source latent? This was not permission for generic resolution,
crop, mask, VAE, sampler, strength, or backend sweeps.

Two separately documented paths were involved:

1. **Historical ImageScale source-fit path.** The Tom Holland smoke and RDJ
   follow-up are recorded in
   [`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md`](docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md).
   This path resizes the source-preservation branch before VAE encoding,
   keeps native face alignment, resizes the returned mask, and leaves the
   native reference branch intact. It is valid provenance, but it is not the
   preferred future loader path.
2. **Direct VHS path.** The completed operator-authorized follow-up is the
   current canonical operational loader for new target-canvas graphs. It uses
   normal `VHS_LoadVideo` with explicit 32-aligned dimensions and wires its
   `IMAGE` directly to Ref2VA reference video, LipForcing, and source VAE.
   See [`docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`](docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md)
   for the exact setup and resolution contract.

The direct VHS output must never be connected to `GetVideoComponents.video`:
official `GetVideoComponents` expects native `VIDEO`, while VHS returns
`IMAGE`. The first draft failed validation for exactly this reason. The
corrected direct-VHS graph also keeps VHS embedded audio disconnected and uses
the exact fitted external WAV through `MiniMaxH3ExactAudioLock`.

The direct VHS preference is about one consistent target-resolution image
tensor across H3 image branches. It is not a claim of better lipsync than the
native graph, and it is not a fix for the unresolved high-resolution quality
problem. For the full audit and stop rule, read
[`docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`](docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md).

For a routine target-only output, require a completed target history and
downloaded MP4. Require a same-seed neutral only for a causal or
behavior-changing claim, an explicitly requested control, or a diagnostic
whose interpretation depends on it. Do not post-resize a high-resolution
render and call it a lower-resolution H3 test.

### Resolution result — 2026-12-14

The operator stopped the first Tom Holland smoke after the deployed runtime
failed before denoising at `LipForcingMask` frame 90 when the detector was fed
`288x160` frames. The failure was `Face not detected`; it was not a model
quality result and produced no video. The safe graph pattern is native face
alignment followed by resizing only the returned mask, while the source
preservation frames are resized before VAE encoding.

The operator then authorized the higher-quality RDJ source. The historical
ImageScale workflow `examples/ref2va_rdj_halfres_source_fit_api.json` completed
on the existing deployed pinned function and produced `960x544`, 24-fps,
107-frame output with the cleaned Despacito-after-3s audio. The later direct
VHS workflow also completed at `960x544`; its separate provenance is in the
direct-VHS document. The operator judged the lower-resolution RDJ result
better than the earlier higher-resolution RDJ Despacito output. Preserve the
completed outputs as references, but do not infer that every resolution or
source will improve and do not start a sweep.
The exact history, output, event sheets, and visual assessment are in
`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md` and the dated local
run directory.

The same workflow also completed on the RDJ source with the cleaned Rap God
vocal at `960x544`, prompt id
`931b2782-50ca-4126-8ff2-a583f6a1cb13`. Its MP4 is recorded under
`runs/ref2va_resolution_rdj_halfres_rapgod_20261214/`. The shorter cleaned
vocal was fitted to the exact H3 duration with trailing silence only. This is
an output/provenance record, not a new quality verdict or permission to start
an audio/resolution matrix.

### Resolution/crop invariant — ImageScale source-fit path — 2026-12-14

The historical RDJ ImageScale half-resolution graph preserves the full source
frame; it does not crop the video. `resolution_source_frames` uses built-in ComfyUI `ImageScale`
with `crop=disabled`, `lanczos`, and an explicit `960x544` canvas before
`VAEEncode`. The LipForcing detector still runs on native source frames for
face-alignment reliability; only its returned mask is resized with
`nearest-exact` and `crop=disabled`. The native reference-video branch remains
the original source tensor. These branches are intentionally separate from the
lower-resolution sampler input.

Do not describe this ImageScale result as exact aspect-ratio preservation. The source is
`1920x1080` (16:9); exact half would be `960x540`, but `540` is not divisible
by 32. `960x544` is the next 32-aligned height, so the full frame is uniformly
stretched vertically by `544/540 = 1.007407` (about `0.74%`). No source pixels
are removed. This is the accepted full-content, grid-constrained canvas, not a
crop. The older `1920x1072` output came from feeding `1920x1080` directly into
the H3 VAE, whose spatial-grid preparation removed 8 vertical pixels; that is
not what happens after the explicit `ImageScale` in the new workflow.

The local implementation proof is `ComfyUI/nodes.py:1892-1922` plus
`ComfyUI/comfy/utils.py:1140-1166`: only `crop="center"` narrows the input;
`crop="disabled"` interpolates the complete input directly to the requested
width and height. Future resolution changes must state explicitly whether they
accept grid-constrained stretch, implement letterbox/padding, or intentionally
crop. Never silently resize or crop the source, and never claim exact aspect
preservation for `960x544`.

The direct VHS path has a different geometry contract: normal VHS uses
center-fit cropping before Lanczos resize. The measured crops were 4 source
pixels per side for Tom `576x320 → 1248x704` and 7 per side for RDJ
`1920x1080 → 960x544`, with no top/bottom crop. Use the direct VHS document
for that path; do not transfer the ImageScale “no source pixels removed” claim
to it.

## Reopening the branch

Only reopen for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. Any such experiment must preserve the accepted baseline, use a new
dated run root, define one falsifiable change, run the explicitly authorized
target arms, and record completed histories, outputs, exact-WAV event sheets,
preservation metrics, and one final verdict. The current five-pair selection
matrix is historical evidence only. It does not authorize another score-bias
target, comparison, or neutral/control run.

## Fresh-chat continuation lock — 2026-12-14

Read `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md` before touching a runner.
It is the authoritative continuation record for the exact validated Modal
image/dependency contract, previous execution mistakes, RDJ provenance, and
the current stop decision.

The timestamped transcript was correct for the exact input audio. Its V4-style
prompt branch was rejected because it did not improve lipsync and introduced
generic-motion/regression risk, not because the transcript was inaccurate.
Do not reopen that branch.

Use only the code-defined `image` in `modal-comfyui/comfyui.py` through
`../scripts/run_ref2va_historical_noop_baseline.py` or a reviewed sequential
wrapper: Volume
`hf-hub-cache-ref2va-lipsync`, GPU `RTX-PRO-6000`, ComfyUI `0.39.0`, Python
`3.12.x` (verify the live patch version), Torch `2.10.0+cu130`, and
`COMFY_PROFILES=h3`. Do not invoke the underlying
`modal-comfyui/h3_score_bias_check.py` transport directly or hand-copy any
`H3_SCORE_BIAS_*` variables; the wrapper sets the hard no-op marker, identity
implementation, and `baseline_target` arm. If the wrapper is unavailable,
stop before preflight and report the tooling mismatch. Do not use a generic
latest image, another CUDA/GPU profile, a second ComfyUI install, or an
invented restart path. The current-weight heuristic search is closed; a new
trained checkpoint, matching adapter, or learned conditioning path is needed
for a new research branch.

### Direct VHS_LoadVideo target result — 2026-12-14

`VHS_LoadVideo` returns `IMAGE`; wire it directly to Ref2VA reference video,
LipForcing, and source VAE, never to `GetVideoComponents.video`. The H3 profile
already includes VideoHelperSuite. Tom cleaned Despacito completed at
`1248x704`; Tom `288x160` failed at LipForcing face detection; RDJ cleaned
Despacito completed at `960x544`. Do not infer a quality improvement from
execution alone or start a resolution sweep. See
`docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`.

The measured VHS center-fit crop is only horizontal: Tom loses 4 source pixels
per side at `1248x704`, RDJ loses 7 per side at `960x544`, and neither loses
top/bottom content. Direct VHS is the canonical operational loader for new
target-canvas graphs because one target-resolution IMAGE feeds the reference,
LipForcing, and source-VAE branches. Keep dimensions 32-aligned; document the
crop and do not call it exact aspect preservation or a lipsync-quality proof.
The pinned Colab setup and compatibility patch are in
`docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`. The complete
higher-resolution limit and documentation audit are in
`docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`.

## Consolidated results and current input inventory — 2026-12-15

The complete current ledger is
[`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md).
Read it before describing a result, selecting a source, or writing a new
runner. It reconciles the recent 720/1080 canvases, RDJ and Chris Evans
comparisons, the 1504x1088 and 1248x704 VHS cases, the 30-second Discord
outputs, the longer cleaned audio inventory, and the historical transport
provenance.

Important corrections carried into the ledger:

- `score_bias/` is not a classification. Inspect the saved manifest. The
  recent Chris Evans cleaned-Despacito pair, RDJ 960x544 pair, 2026-12-15
  direct-VHS Despacito cases, and 30-second Discord cases are baseline only
  where their manifests show `score_bias_enabled=false`, `bias=0.0`, and
  `time_scale=0.0`.
- RDJ 1248x704/1920x1088 artifacts, the older 1920x1072 RDJ Despacito
  artifact, Chris Evans Rap God native artifacts, and the Tom Holland loop
  smoke have active or historical score-bias provenance and are not baseline
  evidence. Do not use them to make a production or resolution claim.
- The successful sequential batch scripts explain historical provenance, but
  they still call the retired `h3_score_bias_check.py` transport with an
  identity shim. Do not invoke them for a new run. If the baseline-only Modal
  transport is unavailable, stop before preflight.
- The timestamped transcript was correct for the exact WAV and was rejected
  only on output quality/regression. Color correction is out of scope.
- 704/768-class output remains the practical quality range. High-resolution
  H3 execution is possible, but the evidence supports a case-dependent
  quality envelope, not a single proven 1080p bug or permission for a sweep.

The fixed baseline, exact Modal image/volume/GPU/Torch contract, direct
`VHS_LoadVideo` wiring, audio-duration rules, known failures, and all current
input/output paths are maintained in that ledger. Update it together with
this file if a future authorized baseline render completes.

### Modal setup and runner reality

The exact weight bootstrap is `../modal-comfyui/scripts/populate_ref2va_volume.py`.
It uses Hugging Face `snapshot_download` and the Modal `huggingface-secret` to
populate the `hf-hub-cache-ref2va-lipsync` Volume with the Ref2VA/Qwen/VAEs,
LipForcing mask, and detector assets. The code-defined image and dependency
setup is `../modal-comfyui/comfyui.py`.

The clean runner `../modal-comfyui/h3_ref2va_baseline.py` was deleted after
aborting at first denoise with native CUDA `invalid argument` and producing no
completed MP4. The recent successful baseline-behavior outputs were produced
by the historical batch scripts via `h3_score_bias_check.py` plus
`score_bias_identity.py`; their saved no-op manifests prove the attention
behavior was unchanged. The controller now hard-fails before Modal image
creation unless `H3_SCORE_BIAS_NOOP_BASELINE=1`,
`H3_SCORE_BIAS_NOOP_RUNNER=historical_noop_scheduler_v1`, the approved identity
implementation, an existing prompt file, and `baseline_target` only are
present. The exact setup order,
environment, failure logs, and input/audio catalogue are in
`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`.

The actual recent batch entrypoints were
`../scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py` and
`../scripts/run_ref2va_two_long_discord_baselines_20261215.py`. They ran
sequentially and waited for a completed MP4 before starting the next case.
For any new source video/audio pair, use
`../scripts/run_ref2va_historical_noop_baseline.py` with a reviewed direct-VHS
graph template and a new empty run root. It accepts arbitrary 32-aligned
canvas/step values while forcing the same no-op contract and writing a
manifest; do not call the Modal controller directly.
Section 12 of the consolidated ledger is the required output-analysis
procedure: classify the manifest, prove completed history and `ffprobe`, use
the exact WAV event sheets, use geometry-appropriate regional metrics, and
review the full video plus event windows at normal speed. RMS/MAE are not
phoneme or lipsync scores.

The optional Pika H3 Flex native Ref2VA adapter is documented in Section 13 of
the ledger. It is staged separately with
`../modal-comfyui/scripts/populate_pika_ref2va_lora.py`, remains untested, and
is not part of the baseline. Do not mix its first compatibility test with the
known 1080-class resolution problem; use the documented 704/768-class smoke
and publisher sampling constraints first.

### RDJ cleaned Despacito partial-run boundary — 2026-12-15

The operator identified the first clear high-resolution problem at about
1.4 seconds. For a future targeted run, use old frame 34 at 24 fps
(`1.416667 s`): discard old frames 0..33 and retain frames 34..106, giving a
new 73-frame H3 timeline (`73 % 17 == 5`). Trim the exact fitted WAV at the
same boundary, regenerate LipForcing on the shortened source, and re-index
the H3 timeline from local frame 0. Never reuse the full-clip mask, latent, or
time metadata. Keep the approved dense baseline fixed and do not run this
segment until explicitly authorized. Full details are in
`docs/REF2VA_RDJ_DESPACITO_PARTIAL_RUN_2026-12-15.md`.

Do not add cutoff decisions for other comparison cases to this instruction
until the operator identifies their bad section.
