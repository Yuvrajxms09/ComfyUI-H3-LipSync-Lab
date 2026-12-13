# Ref2VA baseline vs score-bias cross-video selection test

Date: 2026-12-13
Status: **PLANNED — the operator's only remaining current-weight comparison**

## Objective

Compare the accepted dense Ref2VA baseline against the already-defined native
time-local audio-key score-bias implementation on more than one existing source
video, then select one production default. This is a fixed A/B comparison, not
a new search for another score scale, time window, routing mode, or heuristic.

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
| Chris Hemsworth portrait | `hemsworth_448x864_107f.mp4`, 448x864, 24 fps, 107 frames, 4.458 s | Ready | Baseline and score-bias A/B already completed with DemoDay15; bias is only conditionally positive and source-specific |
| Titanic Leo | `titanic_leo_576x576_107f.mp4`, 576x576, 24 fps, 107-frame acceptance source | Ready | Baseline and score-bias A/B already completed with Tom Cruise; score bias was negative |
| Tom Holland | `tom_holland_576x320_107f.mp4`, 576x320, 24 fps, 107 frames, 4.458 s | Ready | Accepted dense baseline and singing/rap characterization outputs exist; no comparable score-bias selection run is recorded |
| RDJ Iron Man quote | `rdj_iron_man_quote_5p68s_1080p.mp4`, 1920x1080, 29.97 fps, 5.679 s | Prepare first | Catalogued close-up only; normalize frame rate, duration, geometry, and audio-lock behavior before any H3 A/B |

The raw `/Users/yuvraj/Downloads/hemsworth-demoday15.mp4` file is a previously
downloaded output/baseline artifact, not a new source-video contract. The old
Hemsworth 576x320 derivative and the 224x416 FL2VA diagnostic are not valid
substitutes for the accepted 448x864 Ref2VA source.

## Recommended comparison set

Use the completed Hemsworth/DemoDay15 and Titanic/Tom Cruise A/B artifacts as
the first two fixed reference cases; do not rerun them merely to create more
files. Add the following target-only comparisons sequentially on the same
working Modal image and Volume:

1. Tom Holland + Chris Evans speech WAV.
2. Tom Holland + Tom Cruise speech WAV.
3. Only after the first three ready-source decisions are recorded, prepare RDJ
   and run one fixed speech pair if a fourth source is still needed.

The four singing/rap audios are already documented as Tom Holland baseline
characterization cases. They are stress cases, not ordinary-speech winner
cases; do not mix their rhythmic/open-mouth behavior into the primary winner
unless the operator explicitly expands the selection scope.

## Execution contract

For each new pair:

- use the validated Modal Volume `hf-hub-cache-ref2va-lipsync`;
- use the validated `RTX-PRO-6000` image/runtime: ComfyUI `0.39.0`, Python
  `3.12.10`, Torch `2.10.0+cu130`;
- use official Ref2VA, FP16 video VAE, FP32 audio VAE, dense/default attention;
- use 25 steps, `res_multistep`, `simple`, denoise 1.0, seed `424242`;
- use LipForcing, exact audio lock, coupling audio `.05`, reference `.15`,
  blocks `25..49`, energy gate on, global routing, reference subtraction `0..100`;
- run baseline and score-bias target arms sequentially with target-only output;
- verify live `/system_stats`, `/queue`, and `/object_info` before queuing;
- require completed histories, downloaded outputs, exact WAV event sheets, and
  a labeled baseline-vs-score-bias side-by-side for every pair.

The baseline arm is the direct control for this selection comparison. Do not
spend a second neutral GPU pass on every routine pair. Add a neutral only if a
case becomes ambiguous enough that generic motion cannot be judged from the
matched baseline, or if the operator explicitly requests causal neutral proof.

## Winner rule

Score bias is promoted only if it improves event-localized mouth articulation
over baseline on at least three ready source/audio pairs, while preserving
identity, framing, eyes, upper face, background, jaw/teeth/lip texture, and
source-like neutral behavior. A single positive case is not enough.

If results are mixed, if score bias loses on either existing acceptance case,
or if it adds generic mouth motion or texture regression, keep the dense
baseline as production default and retain score bias only as a case-specific
experiment. Whole-video mouth MAE is supporting evidence only; it cannot decide
the winner without normal-speed review and +/-4-frame audio-event review.

After this comparison, do not continue with score-bias amplitude/window sweeps,
transcript variants, gate refreshes, routing variants, reference competition,
or other current-weight heuristics. A further improvement requires a new
trained checkpoint, matching audio adapter, learned conditioning objective, or
new model path.
