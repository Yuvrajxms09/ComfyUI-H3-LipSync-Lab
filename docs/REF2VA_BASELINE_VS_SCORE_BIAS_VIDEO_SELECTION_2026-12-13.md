# Ref2VA baseline vs score-bias cross-video selection test

> **Historical-document notice — 2026-12-18:** This matrix records the older
> 2026-12-13 selection decision. Its statement that the score-bias branch was
> closed is historical and is superseded for ordinary output by the fixed
> Score Bias 2 + AlignRestore selection in
> `REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`. Preserve this
> file for its measurements; do not use its old decision as current policy.

Date: 2026-12-13
Status: **ARCHIVED AND REJECTED — historical record only; never re-queue**

The score-bias branch was closed for the 2026-12-13 research decision. This
file records the old comparison design and its evidence; it is not a runbook,
not an authorization, and not a recipe for a future sweep or identity-wrapper
render. Use the current selected-lane document for ordinary output and
`REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md` only for baseline controls.

The prepared local input package was
`runs/ref2va_score_bias_selection_inputs_20261213/`. It contains fitted audio,
native-resolution source copies, hashes, and no inference outputs. This opening
state is historical; the operator later authorized the comparison. Four usable
pairs completed, while the native RDJ 29.97-fps branch timed out before output.
The completed result record is
`docs/REF2VA_SCORE_BIAS_SELECTION_RESULTS_2026-12-13.md`. Do not re-queue this
matrix.

## Historical objective

The retired experiment compared the accepted dense Ref2VA baseline against the
then-defined native time-local audio-key score-bias implementation on existing
source videos. It was a fixed historical A/B comparison, not a justification
for further score scales, time windows, routing modes, or heuristics.

The baseline and score-bias arms must use the same source, exact audio, prompt,
seed, graph, checkpoint, VAE, sampler, scheduler, steps, mask, block range,
and output contract. The only changed operation is score-bias enabled versus
disabled.

## Fixed arms

Baseline arm:

- score bias disabled through the identity implementation;
- `score_bias_enabled=false`, `bias=0.0`, `time_scale=0.0`;
- all other settings equal to the accepted dense Ref2VA production path.

Score-bias arm:

- the tested native pre-softmax time-local audio-key bias;
- `2.0 * exp(-0.5 * (abs(t_key - t_query) / 8.0)^2)`;
- editable target-video query rows only;
- `cond_audio` and the first 160 target-audio time positions only;
- target-audio tail excluded;
- H3 `position_ids[:,0]`, RMSNorm, RoPE, native backend, masks, and all
  preserved rows unchanged.

Do not change score scale, time scale, audio routing, reference subtraction,
coupling strengths, gate behavior, block range, sampler, VAE, resolution, crop,
mask geometry, prompt format, or checkpoint in this test.

## Source-video inventory and readiness

| Source | Contract | Readiness | Existing evidence |
|---|---|---|---|
| Chris Hemsworth portrait | `hemsworth_448x864_107f.mp4`, 448x864, 24 fps, 107 frames, 4.458 s | Ready | Existing DemoDay15 baseline/score-bias A/B is retained; this requested five-pair matrix includes Hemsworth/DemoDay15 as one of its five pairs |
| Titanic Leo | `titanic_leo_576x576_107f.mp4`, 576x576, 24 fps, 107-frame acceptance source | Ready | Existing Tom Cruise baseline/score-bias A/B is retained; this matrix uses Titanic with `output (8)_extracted.wav` |
| Tom Holland | `tom_holland_576x320_107f.mp4`, 576x320, 24 fps, 107 frames, 4.458 s | Ready | Accepted dense baseline and singing/rap characterization outputs exist; this matrix uses Holland with Rap God and `14s_love2.mp3` |
| RDJ Iron Man quote | `rdj_iron_man_quote_1920x1080_29p97.mp4`, 1920x1080, 29.97 fps, 171 frames, 5.679 s | Ready for graph setup | Native source is preserved; set only the graph output to `960x544` and use the native duration |

The raw `/Users/yuvraj/Downloads/hemsworth-demoday15.mp4` file is a previously
downloaded output/baseline artifact, not a new source-video contract. The old
Hemsworth 576x320 derivative and the 224x416 FL2VA diagnostic are not valid
substitutes for the accepted 448x864 Ref2VA source.

## Historical five-pair matrix

The operator had confirmed five source/audio pairs. The historical design called
for one baseline and one score-bias arm per pair, ten target renders total. No
neutral control was part of that design. The design is closed and must not be
recreated.

| Pair | Source | Audio | Audio handling | Output contract |
|---|---|---|---|---|
| 1 | Chris Hemsworth portrait | DemoDay15 first-4s WAV | Fit the 4.000-s speech file to the source timeline by preserving content and padding only trailing silence | 448x864, native source contract |
| 2 | Titanic Leo | `output (8)_extracted.wav` | Fit the 5.178-s source to the exact prepared H3 timeline by trimming or trailing-silence padding as required; record the derivative and hash | 576x576, native source contract |
| 3 | RDJ Iron Man quote | Despacito WAV | Keep the native source unchanged; fit the 10-s audio to the native 5.679-s timeline and set output resolution in the graph | 960x544 output; half of 1920x1080 rounded to the nearest 32-multiple |
| 4 | Tom Holland | Rap God MP3 | Fit the 4.041-s source audio to the 4.458-s Holland timeline with trailing silence only | 576x320, 107 frames |
| 5 | Tom Holland | `14s_love2.mp3` | Trim the 14.446-s mono MP3 to the exact 4.458-s H3 timeline; never send the full file through Exact Audio Lock | 576x320, 107 frames |

## Exact duration rule

Each inference must use matching **effective** durations: the prepared source
video timeline and the prepared target audio must end at the same H3 timeline.
The container's nominal duration is not sufficient; use the actual frame count
and graph contract.

- If audio is longer than the effective video timeline, trim it at the timeline
  boundary. Do not time-stretch it.
- If audio is shorter, preserve it unchanged and append trailing digital silence
  until the effective video timeline ends. Do not loop or invent audio.
- Save the fitted audio beside the run, record its duration and SHA256, and keep
  the original source file unchanged.
- The supplied audio remains the only target soundtrack; source-video embedded
  audio must not silently replace it.

The existing Hemsworth/DemoDay15 and Titanic/Tom Cruise A/B artifacts remain
historical evidence. They do not alter the requested count: the requested
matrix was five pairs, baseline plus score bias for each, ten target renders;
it is now closed with the RDJ exception recorded in the result file.
The four singing/rap cases already run on Tom Holland remain separate
characterization evidence and are not silently substituted for this matrix.

## Historical execution contract — not reusable

The following records the settings used or intended for the historical work. It
does not authorize a new pair:

- use the validated Modal Volume `hf-hub-cache-ref2va-lipsync`;
- use the validated `RTX-PRO-6000` image/runtime: ComfyUI `0.39.0`, Python
  `3.12.x` verified through live `/system_stats`, Torch `2.10.0+cu130`;
- use official Ref2VA, FP16 video VAE, FP32 audio VAE, dense/default attention;
- use 25 steps, `res_multistep`, `simple`, denoise 1.0, seed `424242`;
- use LipForcing, exact audio lock, coupling audio `.05`, reference `.15`,
  blocks `25..49`, energy gate on, global routing, reference subtraction `0..100`;
- the historical design used one baseline target arm and one score-bias target
  arm per pair;
- do not run any neutral arm for this matrix;
- verify live `/system_stats`, `/queue`, and `/object_info` before queuing;
- require completed histories, downloaded outputs, exact WAV event sheets, and
  a labeled baseline-vs-score-bias side-by-side for every pair.

The baseline arm is the direct control for this selection comparison. A neutral
control is intentionally excluded by the operator from this ten-render matrix.
Do not add one unless the operator explicitly changes the scope.

## Historical winner rule

The old selection rule would have promoted score bias only if it improved
event-localized mouth articulation
over baseline on at least three of the five source/audio pairs, while preserving
identity, framing, eyes, upper face, background, jaw/teeth/lip texture, and
source-like neutral behavior. A single positive case is not enough.

If results are mixed, if score bias loses on either existing acceptance case,
or if it adds generic mouth motion or texture regression, the 2026-12-13 rule
kept the dense baseline as production default and retained score bias only as a
case-specific experiment. That historical rule was superseded by the operator's
2026-12-17 fixed Score Bias 2 + AlignRestore selection for ordinary output; the
dense baseline remains the control. Whole-video mouth MAE is supporting
evidence only; it cannot decide the winner without normal-speed review and
/-4-frame audio-event review.

The comparison is complete. Do not continue with score-bias amplitude/window sweeps,
transcript variants, gate refreshes, routing variants, reference competition,
or other current-weight heuristics. A further improvement requires a new
trained checkpoint, matching audio adapter, learned conditioning objective, or
new model path.
