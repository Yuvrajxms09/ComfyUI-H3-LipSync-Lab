# Agent instructions for ComfyUI-H3-LipSync-Lab

Read these before changing the H3 lipsync node or proposing a render:

1. `README.md`
2. `docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md`
3. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`
4. `docs/MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`
5. `docs/REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`
6. `docs/REF2VA_FINAL_BASELINE_MODAL_RUNBOOK_2026-12-13.md`
7. `docs/REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md`
8. `docs/REF2VA_SINGING_AUDIO_CASE_CATALOG_2026-12-13.md`
9. `docs/REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md`
10. `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`

## Current decision

The current-weight MiniMax H3 Ref2VA lipsync heuristic investigation is closed.
The authorized cross-video selection test is complete for four usable pairs and
is recorded in
`runs/ref2va_score_bias_selection_20261213/README.md`. It compared the accepted
baseline with the already-defined fixed score-bias arm; it was not a sweep or a
new heuristic search. The score-bias arm did not produce a repeatable
event-localized lipsync improvement and is rejected as a production
replacement. Keep the dense accepted Ref2VA workflow as the production
default. The older RDJ native 960x544 selection attempt timed out before
output; the later documented source-fit 960x544 workflow completed and is the
only valid lower-resolution result. The separate mild color/brightness shift
is historical and explicitly out of scope for current lipsync work. Do not
spend Modal or engineering time on color correction, retagging, luma
calibration, VAE display changes, or player metadata unless the operator
explicitly reopens that task.
The completed cross-video selection did not reproduce a score-bias improvement:
Hemsworth was effectively tied, Titanic was effectively tied, and the two Tom
Holland singing/rap cases favored the baseline because score-bias changes were
broader rather than event-localized. It is not a global replacement. The RDJ
960x544 case timed out before output and is not a quality result. The
transcript-related branch is also closed. The manually timestamped V4-style
prompt probe was completed using the correct transcript for the exact input
audio and rejected because it did not improve lipsync and added generic
motion/regression risk. No new transcript render is authorized; do not reopen
the branch. See
`docs/REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`.
Do not promote or repeat that output.

The singing/rap inputs are catalogued separately in the workspace run package
and are not ordinary-speech acceptance evidence. Before testing one, read the
singing/rap catalog and normalize the source/audio contract explicitly. For a
routine user-requested target render, run only the target arm; do not spend a
second GPU pass on a neutral control. The target-only Modal switch is
`H3_SCORE_BIAS_ARMS=target` and is documented in the target-only runbook. Use
`H3_SCORE_BIAS_ARMS=target,neutral` only when making a causal/engineering
claim, validating a behavior-changing patch, or when the operator explicitly
asks for the control. Do not launch a matrix or sweep because the assets are
available. The specifically authorized five-pair selection matrix is an
exception: it uses exactly ten target renders, baseline plus score bias for
each pair, and no neutral controls.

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
`3.12.10`, Torch `2.10.0+cu130`, and dense/default attention. The correct
Hemsworth source is `hemsworth_448x864_107f.mp4` at 448x864, 107 frames; never
substitute the raw 462x868 source or the 576x320 derivative. Do not restart a
Modal worker or create a fresh CUDA image to work around a mismatch. Require
live `/system_stats`, `/queue`, and `/object_info` proof before any explicitly
authorized future run.

For the planned matrix, the prepared audio and prepared source-video timeline
must have matching effective durations. Trim overlong audio at the H3 boundary;
pad short audio only with trailing silence; never time-stretch, loop, or send a
longer original file through Exact Audio Lock. Record each fitted-audio hash.

Do not start Modal, Colab, Chrome, or another GPU render for current-weight
score-bias, reference-key competition, energy-gate, routing, residual,
strength, block, time-scale, sampler, VAE, LoRA, crop, resolution, mask, or
backend variants outside the single fixed cross-video baseline-vs-score-bias
selection test. Do not infer a new mechanism from a plausible frame, filename,
tensor shape, equal file size, or aggregate MAE.

Do not run a timestamped-transcript experiment, alternate prompt format,
transcript sweep, ASR variant, timestamp precision variant, or segmentation
variant. The transcript-related branch is closed after the rejected V4-style
probe; reopening requires an explicit scope change involving new learned
conditioning or a new model path.

## Operator-authorized resolution exception — 2026-12-14

The operator has reopened exactly one narrow resolution question: test whether
the accepted Ref2VA graph can generate a true lower-resolution output when the
source-preservation and LipForcing branches are resized before VAE encoding.
This is not permission to reopen generic resolution, crop, mask, VAE, sampler,
strength, or backend sweeps.

The required first test is the documented Tom Holland normal-speech case in
[`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md`](docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md).
Use the committed example graph
[`examples/ref2va_tom_holland_halfres_source_fit_api.json`](examples/ref2va_tom_holland_halfres_source_fit_api.json).
It adds built-in ComfyUI `ImageScale` before the existing source `VAEEncode`
and `LipForcingMask`, sets the H3 canvas to `288x160`, and leaves the native
reference-video conditioning at the original source tensor. It must run on the
existing validated Modal Volume/image contract, with no score-bias behavior.

The previous direct `MiniMaxH3ReferenceToVideo` width/height change is not a
valid resize test because `SetLatentNoiseMask` does not resize samples and
`LTXVConcatAVLatent` preserves the supplied video latent. The original plan to
try Tom Holland first was explicitly superseded after its detector failure;
the completed RDJ result below is the only authorized resolution result.
Do not post-resize a high-resolution render and call it a lower-resolution H3
test. Require completed target and same-seed neutral histories, exact output
dimensions, and visual/event review before deciding whether this seam is useful.
Record one verdict and exactly one next action in the test document.

### Resolution result — 2026-12-14

The operator stopped the first Tom Holland smoke after the deployed runtime
failed before denoising at `LipForcingMask` frame 90 when the detector was fed
`288x160` frames. The failure was `Face not detected`; it was not a model
quality result and produced no video. The safe graph pattern is native face
alignment followed by resizing only the returned mask, while the source
preservation frames are resized before VAE encoding.

The operator then authorized the higher-quality RDJ source. The committed
workflow `examples/ref2va_rdj_halfres_source_fit_api.json` completed on the
existing deployed pinned function and produced `960x544`, 24-fps, 107-frame
output with the cleaned Despacito-after-3s audio. The operator judged this
lower-resolution output better than the earlier higher-resolution RDJ
Despacito output. Preserve it as a positive reference for this workflow. Do
not infer that every resolution or source will improve; do not start a sweep.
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

### Resolution/crop invariant — 2026-12-14

The RDJ half-resolution graph preserves the full source frame; it does not
crop the video. `resolution_source_frames` uses built-in ComfyUI `ImageScale`
with `crop=disabled`, `lanczos`, and an explicit `960x544` canvas before
`VAEEncode`. The LipForcing detector still runs on native source frames for
face-alignment reliability; only its returned mask is resized with
`nearest-exact` and `crop=disabled`. The native reference-video branch remains
the original source tensor. These branches are intentionally separate from the
lower-resolution sampler input.

Do not describe this as exact aspect-ratio preservation. The source is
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

## Reopening the branch

Only reopen for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. Any such experiment must preserve the accepted baseline, use a new
dated run root, define one falsifiable change, run the explicitly authorized
target arms, and record completed histories, outputs, exact-WAV event sheets,
preservation metrics, and one final verdict. The current five-pair selection
matrix uses baseline plus score-bias targets only; it does not include neutral
controls.

## Fresh-chat continuation lock — 2026-12-14

Read `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md` before touching a runner.
It is the authoritative continuation record for the exact validated Modal
image/dependency contract, previous execution mistakes, RDJ provenance, and
the current stop decision.

The timestamped transcript was correct for the exact input audio. Its V4-style
prompt branch was rejected because it did not improve lipsync and introduced
generic-motion/regression risk, not because the transcript was inaccurate.
Do not reopen that branch.

Use only the code-defined `image` in `modal-comfyui/comfyui.py` through the
existing `h3_score_bias_check.py` transport: Volume
`hf-hub-cache-ref2va-lipsync`, GPU `RTX-PRO-6000`, ComfyUI `0.39.0`, Python
`3.12.10`, Torch `2.10.0+cu130`, and `COMFY_PROFILES=h3`. Do not use a generic
latest image, another CUDA/GPU profile, a second ComfyUI install, or an
invented restart path. The current-weight heuristic search is closed; a new
trained checkpoint, matching adapter, or learned conditioning path is needed
for a new research branch.
