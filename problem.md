# Ref2VA lip-sync failure problem

## Paste-ready agent brief — read this first

This entire file is the problem statement and evidence pack. Read it from top
to bottom before proposing a solution. The task is to perform a senior-level,
evidence-based root-cause analysis of the H3 lip-sync failures described below,
not to start an inference run immediately.

### What the agent must explain

Reconcile all of these facts in one technically coherent explanation:

1. The same cleaned Rap God audio works on RDJ at `1248x704` but fails on the
   same RDJ case at the `1920x1088` H3-aligned canvas.
2. The same Rap God audio works on several other nominal `1920x1080` videos,
   whose actual H3-aligned output is also `1920x1088`.
3. Jude fails with Rap God at `576x1024` but works with other audio identities.
4. Chris Hemsworth fails with the simple Discord audio at `448x864`, where the
   result largely follows the source mouth movement instead of Discord speech.

The analysis must determine what is genuinely common across these failures,
what is specific to RDJ high resolution, and which explanations are ruled out
by the successful counterexamples. Do not force a single explanation if the
evidence supports multiple interacting mechanisms.

### Hard operating constraints

- Do not run inference, open Chrome/Colab, launch Modal, rebuild an image,
  redownload weights, modify the production graph, or start a parameter sweep
  while doing the initial analysis.
- Do not repeat any experiment listed under **What has already been tried**.
- Do not propose another scalar change to audio strength, reference strength,
  gate, Score Bias, resolution, FPS, mask growth, routing, prompt, audio
  cleanup, LoRA, VAE, attention backend, or postprocessing and call it a new
  mechanism.
- Treat the current Score Bias 2 + MelBand + LipForcing + AlignRestore lane as
  the production contract and the dense baseline as the regression control.
- Treat the graph's two audio consumers as separate until proven otherwise:
  raw audio enters `MiniMaxH3AddGuide` as `cond_audio`, while the MelBand vocal
  output enters `MiniMaxH3TimedAudio` and `MiniMaxH3ExactAudioLock`. Do not
  describe this as one raw-to-MelBand-to-H3 path.
- Keep `reference_strength=.15` correctly defined: it scales the custom
  moving-reference subtraction residual; it is not a native source-video
  strength knob.
- Separate confirmed facts, measured correlations, hypotheses, and speculation.
  Never present “source dominance,” “attention dilution,” or “model
  limitation” as a proven root cause without evidence.

### Required analysis sequence

1. Build a compact evidence table for every failure and success case, including
   source, requested canvas, actual H3 canvas, audio identity, lane, and verdict.
2. Read the existing trace reports and code paths referenced in this file.
   Verify what each metric actually measures before using it as causal evidence.
3. Map every proposed mechanism against the completed experiment list. Mark it
   **already tested**, **partially constrained**, or **genuinely untested**.
4. Identify only the genuinely untested mechanisms that could explain the
   cross-case pattern. Prefer read-only source/trace analysis first.
5. For each surviving mechanism, state the predicted observation, the falsifier,
   and the minimum artifact needed to test it. Do not recommend a run unless it
   changes one genuinely new variable and has a hard failure condition.
6. End with one of two clear outcomes: (a) a minimal, novel next diagnostic
   that is justified by the evidence, or (b) a defensible conclusion that the
   current evidence cannot distinguish the remaining mechanisms.

### Required response format

Return the analysis in this order:

1. Root-cause assessment in plain English.
2. Proven facts and counterexamples.
3. What the existing traces do and do not prove.
4. Previously tested ideas that must not be repeated.
5. Genuinely untested candidate mechanisms, ranked by explanatory power.
6. Read-only checks required before any new render.
7. One minimal next step, or an explicit “no justified next experiment.”

No inference is authorized by this file. A future render requires a separate
explicit user request after the novelty gate above has been satisfied.

**Status:** unresolved engineering problem; documentation only. This file does
not authorize a render, parameter sweep, Modal run, image rebuild, or graph
change.

**Purpose:** give a new engineering agent one paste-ready description of the
failure, the current production contract, the evidence already collected, the
experiments already rejected, and the limits of what has actually been proved.

## Problem in one paragraph

The native Ref2VA lip-sync workflow can produce good audio-driven mouth motion
with the same Rap God audio on some sources, but fails on particular
source/audio/resolution contexts. The clearest case is RDJ: the cleaned Rap God
works on the same RDJ source at `1248x704`, but the `1920x1088` aligned output
has bad lip-sync, especially near the beginning. This is not a universal 1080p
limit: the same Rap God works on multiple other nominal `1920x1080` videos,
whose H3-aligned outputs are also `1920x1088`. It is also not only a difficult
Rap God problem: Chris Hemsworth fails with the simple Discord audio at
`448x864`, where the output largely follows the source video's existing mouth
movement instead of the supplied speech. The current evidence supports a
source-audio-context interaction, with a measured high-resolution packed-token
stress signature for RDJ, but no single microscopic root cause or reliable fix
has been identified.

## What the current pipeline is doing

The selected ordinary-output lane is Score Bias 2 plus notebook-parity
AlignRestore at native 24 FPS. The dense native Ref2VA path is the regression
control. The fixed contract is:

```text
checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE: FP16
audio VAE: FP32
attention: dense/default
steps: 25
sampler: res_multistep
scheduler: simple
denoise: 1.0
seed: 424242
FPS: native 24
LipForcing: fixed mask, latent conversion, zero spatial/temporal growth
audio lock: exact supplied WAV
audio_strength: 0.05
reference_strength: 0.15
coupling blocks: 25..49
residuals: normalized
energy gate: enabled
reference subtraction: steps 0..100
Score Bias: enabled, bias 2.0, time scale 8.0
postprocess: LipForcingNotebookPostprocess / notebook-parity AlignRestore
LoRA/acceleration adapter: none
```

The submitted graph has two distinct audio paths from the same uploaded WAV:

```text
raw uploaded audio ───────────────────────────────→ MiniMaxH3AddGuide
                                                     → cond_audio / positive guide conditioning

raw uploaded audio → MelBandRoFormerSampler(vocals)
                   → MiniMaxH3TimedAudio
                   → MiniMaxH3ExactAudioLock
                      → target AV latent audio path
                      → final CreateVideo audio output
```

`MiniMaxH3AddGuide` also receives the `frame_idx` output from
`MiniMaxH3TimedAudio`, so the graph shares the H3 timeline while still using
the raw uploaded waveform as the guide-audio payload. The original supplied
audio is muxed back into the final MP4 by the runner. Therefore a final MP4
containing the original audio does not prove which internal audio signal drove
each conditioning route; the guide path, locked AV-latent path, and decoded
mouth motion must be assessed separately.

This raw-guide versus MelBand-locked-audio split is a real, currently
unisolated mechanism. It is a higher-priority read-only investigation candidate
than another scalar strength sweep, but it must not be called the root cause
until the submitted graph and traces demonstrate a causal difference.

`audio_strength=.05` scales the custom normalized audio residual on editable
target-video rows. `reference_strength=.15` scales subtraction of the custom
moving-reference residual. It is **not** a native knob that directly turns the
source-video strength down. AlignRestore is a post-decode pixel compositing
step: it preserves/restores source pixels around the edit boundary but cannot
invent missing phoneme timing. Score Bias changes attention-score emphasis; it
is not a different checkpoint or a trained phoneme recognizer.

## Reproducible failure matrix

The following results are operator-reviewed quality observations supported by
completed manifests/history and, for the four core Rap God cases, output-neutral
trace reports.

| Source/video | Input or requested canvas | H3-aligned output | Audio | Observed result | What it proves |
|---|---:|---:|---|---|---|
| RDJ Iron Man close-up | nominal `1920x1080` | `1920x1088` | cleaned Rap God | Bad lip-sync, especially early; mouth timing is weak/slow | RDJ has a high-resolution Rap God failure |
| Same RDJ source | `1248x704` | `1248x704` | same cleaned Rap God | Good in the reviewed low-resolution case | High resolution contributes to this RDJ failure, but is not the whole problem |
| Let Them | nominal `1920x1080` | `1920x1088` | cleaned Rap God | Good/accepted | `1920x1088` does not always fail |
| What Makes People Attractive | nominal `1920x1080` | `1920x1088` | cleaned Rap God | Good/accepted | Same high-resolution counterexample |
| How to Make Mean Women Tiptoe | nominal `1920x1080` | `1920x1088` | cleaned Rap God | Good/accepted | Same high-resolution counterexample |
| Titanic Leo | `576x576` | `576x576` | cleaned Rap God | Good/accepted | Rap God is not globally unusable |
| Jude Bellingham | `576x1024` | `576x1024` | cleaned or unclean Rap God | Very bad; little useful motion in roughly the first two seconds and sparse word alignment afterward | Rap God can fail below 1080p and on an aligned grid |
| Jude Bellingham | `576x1024` | `576x1024` | cleaned Despacito or Discord | Good/very good | Jude is not globally unusable |
| Chris Hemsworth | `448x864` | `448x864` | simple Discord audio | Failed; output largely reproduces the source video's existing mouth/lip movement instead of following Discord speech | Failure is not restricted to Rap God, 1080p, or difficult audio |
| Chris Evans | high-resolution comparison case | high-resolution comparison case | Rap God | Average/intermediate by operator review | Rap God quality varies by source context |

The three high-resolution Rap God controls were requested as `1920x1080`
videos. H3's production canvas is 32-pixel aligned, so the actual generated
grid is `1920x1088`. They must not be rewritten as `1504x1088` cases.

## Exact RDJ evidence

### RDJ high: failing case

- Source: `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_iron_man_quote_1920x1080_24fps_107f.mp4`
- Nominal source: `1920x1080`; generated H3 canvas: `1920x1088`
- Audio transport: `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav`
- Audio: cleaned Rap God waveform padded/fitted to `4.450 s`, PCM16 mono, 32 kHz
- Matched trace case: `runs/ref2va_rapgod_root_cause_diagnostic_20261216/rdj_1920x1088/`
- Trace prompt: `6e32c28c-7242-428b-bb20-5699a377815d`
- Trace mode: dense baseline, `score_bias_enabled=false`, output-neutral instrumentation
- Trace output: `rdj_1920x1088/output/persistent_baseline_01.mp4`
- Selected-lane inspection output: `runs/ref2va_rdj_rapgod_1920x1088_score_bias2_alignrestore_24fps_141grid_20261218/output/persistent_score_bias_notebook_alignrestore_01_trimmed_to_input.mp4`
- Selected-lane proof: Score Bias 2 and `LipForcingNotebookPostprocess` are proved by its manifest
- Visual verdict: bad lip-sync, especially at the beginning

The output-resolution distinction matters: the input file is nominally
`1920x1080`, while the H3 graph uses the 32-aligned `1920x1088` canvas. The
reported failure is therefore a high-resolution/context failure, not a claim
that every exact `1920x1080` file is processed without alignment.

### RDJ low: working counterexample

- Source/canvas: `1248x704`
- Same cleaned Rap God family and same native Ref2VA baseline contract
- Matched trace case: `runs/ref2va_rapgod_root_cause_diagnostic_20261216/rdj_1248x704/`
- Trace prompt: `504c1eca-005b-4966-8836-60f54284233d`
- Trace output: `rdj_1248x704/output/persistent_baseline_01.mp4`
- Visual verdict: good in the reviewed low-resolution case

This is the strongest same-source/same-audio counterexample to a pure audio
explanation. It also shows that reducing the canvas can help this RDJ case.
It does **not** establish that downscaling is a universal fix, because Jude
fails at `576x1024` and several other sources work at `1920x1088`.

## Exact Hemsworth + Discord evidence

- Source: `runs/ref2va_score_bias_selection_inputs_20261213/inputs/videos/hemsworth_448x864_107f.mp4`
- Source and output resolution: `448x864`
- Audio: `runs/ref2va_rdj_audio_fit_20261215/discord_voice_first4p45_32k_mono.wav`, approximately `4.45 s`
- Run: `runs/ref2va_hemsworth_discord_score_bias2_melband_alignrestore_20261219/`
- Prompt: `c197ea6e-6b17-48ab-bca5-9390a7a3e016`
- Workflow: `examples/ref2va_production_score_bias_melband_alignrestore_vhs_graph_template_api.json`
- Output: `output/persistent_score_bias_melband_alignrestore_01.mp4`
- Output media: `448x864`, 24 FPS, 107 frames, `4.458333 s` video
- Fixed lane: Score Bias 2, bias `2.0`, time scale `8.0`, MelBand conditioning,
  fixed LipForcing mask, zero growth, `.05/.15` coupling, blocks `25..49`,
  energy gate on, reference subtraction `0..100`, exact audio lock, and
  notebook-parity AlignRestore
- Visual verdict: failed lipsync; the result largely followed the source
  video's pre-existing mouth movement rather than Discord speech

This case is important because Discord was considered an easier audio and the
canvas was not high-resolution. It rules out the shorthand explanation “only
fast Rap God at 1080p fails.” The source/reference-dominance interpretation is
plausible, but this run alone does not prove that source strength caused the
failure.

## What the instrumentation found

The four matched output-neutral traces used the same cleaned Rap God transport,
seed, 107-frame contract, dense baseline, and exact audio lock on Leo, Jude,
RDJ low, and RDJ high.

### Audio/mask path was active

- Audio transport and exact audio lock were present.
- Early energy gates were normal: Leo `.9855`, Jude `.9761`, RDJ low `.9788`,
  RDJ high `.9824`.
- Conditional mask weights were nonzero: Leo `.8744`, Jude `.8611`, RDJ low
  `.8612`, RDJ high `.8742`.
- There was no first-two-second gate blackout and no missing custom residual.
- RDJ low succeeded despite lower global mask coverage than Jude, so global mask
  coverage alone is not the quality predictor.

### Packed-token/attention signature for RDJ high

| Case | Target video rows | Reference video rows | Audio rows | Target-audio share | Step-2 target-video attention | Step-2 reference-image attention |
|---|---:|---:|---:|---:|---:|---:|
| RDJ low `1248x704` | `27,456` | `27,456` | `356` | `.591%` | `.67970` | `.16252` |
| RDJ high `1920x1088` | `65,280` | `32,256` | `356` | `.344%` | `.76099` | `.11134` |

At high resolution, target-video rows grow much faster than reference rows
under the native reference-canvas policy while audio stays fixed at 356 rows.
Target-video self-attention rises and reference attention falls. This is a
measured contributor/signature for RDJ high and a credible mechanism for audio
signal dilution, but not a complete root cause: the other successful
`1920x1088` Rap God videos disprove resolution alone as a sufficient condition.

### Jude does not fit the RDJ-only explanation

Jude has aligned target/reference grids and fails at `576x1024`. It also works
with other audio identities. The trace therefore rules out “RDJ's high-res
packed-grid asymmetry explains every failure.” It leaves the learned
source-audio-context interaction unresolved.

## What has already been tried

The following are completed negative or non-conclusive investigations. Do not
repeat them as blind searches:

1. **Cleaned versus uncleaned Rap God on Jude.** Both failed. The uncleaned
   rerun also returned only 3.75 s from a 4.0 s staged contract; that tail
   discrepancy must not be used as proof that the full uncleaned clip was tested.
2. **Audio strength.** `.10` and `.20` increased motion and source-mouth drift
   but did not restore word timing. The accepted `.05` setting remains fixed.
3. **Reference strength.** `0` did not restore timing; `.30` damaged the lower
   face; `1.0` caused blocky/mosaic mouth and lower-face collapse. `.15` is the
   accepted value and is not a native source-video-strength knob.
4. **Energy gate.** Turning it off was visually close to baseline and did not
   restore timing.
5. **Score Bias 2.** It can broaden or strengthen mouth movement on difficult
   cases, but did not repair Jude/Rap God word timing. It is a configuration of
   the attention transport, not a new trained model.
6. **Prompt changes and cleaned vocal extraction.** They did not produce a
   meaningful repair for the recurring Rap God failures.
7. **Notebook-parity AlignRestore/postprocessing.** It fixed the geometry and
   preserves/restores pixels around the face edit, but cannot create missing
   H3 phoneme timing. The RDJ/Hemsworth failure is present at the H3 motion
   decision, not solved by paste-back.
8. **30 FPS generation.** The tested short RDJ 30-FPS lane produced visible
   mouth/articulation artifacts and was rejected for production. Native 24 FPS
   remains fixed.
9. **Resolution observations.** RDJ low is better than RDJ high, but other
   videos work at the same high aligned canvas and Jude fails at a lower one.
   A generic resolution sweep is therefore not a root-cause test.

## What is proven versus unresolved

### Proven or strongly supported

- This is pair/context-dependent, not a blank output or worker failure.
- The audio reaches H3; audio lock, gates, masks, and custom residuals are
  active in the traced cases.
- Rap God is not globally unusable.
- 1080-class resolution is not globally unusable.
- Jude is not globally unusable.
- RDJ high has a concrete target/reference token-grid and attention shift
  relative to RDJ low.
- The current scalar knobs change motion amplitude or damage, but do not
  recover reliable word timing.

### Not proven

- A single mask-placement error.
- A universal 1080p limit.
- A universal Rap God preprocessing defect.
- That `reference_strength=.15` directly controls source-video dominance.
- A specific Qwen vision failure, attention head, block, timestep, or tensor.
- A reliable fix in the current Ref2VA weights.

The correct label is:

> **Source-audio-context interaction with an unresolved learned-conditioning
> mechanism. RDJ high has an additional measured packed-context stress
> signature; neither resolution nor Rap God alone explains all failures.**

## Rules for the next agent

Do not claim this is solved from a filename, a queued prompt, a plausible graph,
or a generic mouth-motion metric. Do not start another scalar sweep of audio
strength, reference strength, gate, routing, mask growth, resolution, score
bias, LoRA, VAE, or FPS.

### Novel-solution gate

Before suggesting a fix or spending any inference budget, the agent must:

1. State the proposed mechanism in one sentence.
2. Point to the exact item in **What has already been tried** that is closest
   to it and explain why the proposal is genuinely different. If it is the
   same mechanism with a different scalar, label it already tried and do not
   run it.
3. Identify the one code path, tensor interaction, or runtime behavior that
   has not yet been tested. “Try another value,” “try another resolution,”
   “try another prompt,” and “try another audio cleanup” are not new
   mechanisms here.
4. First perform read-only source/trace analysis and state the expected
   observation, the falsifier, and the hard failure condition. No render is
   allowed merely because a hypothesis sounds plausible.
5. Preserve the accepted production contract and create a separately named
   experiment only if the new mechanism survives the read-only review. The
   accepted lane must remain available as the regression control.

The agent must explicitly answer these questions before any future run:

- Is this a new mechanism, or a repeat of a completed strength/gate/score,
  resolution, FPS, prompt, audio-cleaning, mask, LoRA, VAE, or postprocessing
  experiment?
- Which existing trace or output would this explain better than the current
  source-audio-context conclusion?
- What result would prove the hypothesis wrong without relying on subjective
  “more mouth movement” alone?
- What exact artifact will be saved if the run completes, and what is the hard
  stop if it does not?

If the investigation is explicitly reopened, the first step is a read-only
comparison of the existing trace reports. A new causal test must use the same
source, same audio, same seed, same graph, and a completed matched target and
neutral/control trace, then inspect time-local editable-mouth audio-key mass
and audio/reference residual vectors. It must be accepted only if it improves
audio-localized mouth timing while preserving neutral identity, upper-face,
background, jaw/teeth texture, and source drift.

## Source documents and artifacts

Read these before proposing any fix:

1. [`REF2VA_JUDE_RAPGOD_CANONICAL_DIAGNOSTIC_HANDOFF_2026-12-17.md`](docs/REF2VA_JUDE_RAPGOD_CANONICAL_DIAGNOSTIC_HANDOFF_2026-12-17.md)
2. [`REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md)
3. [`REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`](docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md)
4. [`REF2VA_LIPFORCING_POSTPROCESS_PARITY_20261217.md`](docs/REF2VA_LIPFORCING_POSTPROCESS_PARITY_20261217.md)
5. Local trace report: `runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md`
6. Local coupling matrix: `runs/ref2va_jude_clean_rapgod_coupling_batch_20261216_padded/README.md`

The local `runs/` paths are provenance from the shared workspace. The checked-
in documents above contain the interpretation and no-repeat rules; a new agent
must not assume that a local output filename alone proves which graph or lane
produced it.
