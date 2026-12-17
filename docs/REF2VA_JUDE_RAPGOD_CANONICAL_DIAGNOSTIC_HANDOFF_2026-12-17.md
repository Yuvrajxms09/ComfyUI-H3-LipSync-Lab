# Canonical Jude Bellingham / Rap God diagnostic handoff

**Status:** closed diagnostic record; no new inference is authorized by this
file.

**Purpose:** paste this entire document into a new engineering agent before it
proposes a fix. It is the consolidated context for the Jude Bellingham,
canonical Rap God, RDJ resolution, Hemsworth, Leo, and successful high-
resolution control cases.

## Executive conclusion

The current native Ref2VA pipeline has a **source–audio–context interaction**.
The canonical Rap God audio is transported correctly and works on some faces
and canvases, but its word-level mouth timing is unreliable on specific source
and resolution contexts:

- Jude Bellingham at `576x1024`: very bad lipsync, with little useful motion in
  roughly the first two seconds and only sparse word alignment afterward.
- RDJ at `1920x1088`: bad lipsync, especially early.
- Chris Hemsworth: bad Rap God result by operator review.
- Chris Evans: average/intermediate Rap God result by operator review.

The same Rap God family works well on Titanic Leo, RDJ at the reviewed
704-class/half-resolution canvases, and the three nominal `1920x1080` control
videos whose actual H3 output grid is `1920x1088`:

- Let Them;
- What Makes People Attractive;
- How to Make Mean Women Tiptoe.

Jude itself works well on other audio identities, including cleaned Despacito
and Discord. Therefore none of the following is a sufficient explanation by
itself:

- “Rap God is unusable” — false;
- “Jude's source video is broken” — not established;
- “the LipForcing mask is simply absent” — false in trace data;
- “1080p always fails” — false;
- “the audio strength is too low” — the controlled sweep did not support this;
- “Score Bias 2 fixes it” — false; it broadens movement but does not restore
  defensible timing.

The trace proves normal audio transport, exact audio lock, early editable rows,
active gate values, and nonzero custom residuals. It does **not** identify a
single microscopic tensor or phoneme-level root cause. The manager-level
statement must remain:

> Rap God is present and injected, but the learned Ref2VA denoising trajectory
> does not convert it into reliable mouth timing for every source/audio/canvas
> combination. RDJ high has an additional measured target/reference token-grid
> asymmetry. Jude fails at `576x1024`, so the RDJ resolution effect is a
> contributor, not the universal explanation.

## 1. Operator-observed symptoms

### Jude

- Source: close-up Jude Bellingham video at `576x1024`.
- Cleaned Rap God: very bad lipsync.
- Unclean Rap God: also very bad lipsync.
- The first approximately two seconds show little or no useful lip timing;
  some later mouth motion aligns with some words, but most articulation is not
  phoneme-credible.
- Cleaned Despacito and Discord on the same Jude source were reviewed as good or
  very good.
- Chris Evans and DemoDay15 Jude runs completed, but their separate visual
  verdicts were not formally recorded in the ledger.
- Love2 baseline and Score Bias 2 runs completed; they are comparison artifacts,
  not evidence that Rap God is fixed.

### RDJ

- The same cleaned Rap God works in the reviewed lower-resolution/704-class
  cases, including `1248x704` and a separate `960x544` half-resolution case.
- The approximately 1080-short-edge `1920x1088` case is bad, especially at the
  beginning.
- RDJ's resolution sensitivity is real in the reviewed artifacts, but it cannot
  explain Jude because Jude fails at `576x1024`.

### Other source controls

- Titanic Leo `576x576` + the same cleaned Rap God: good.
- Let Them, What Makes People Attractive, and How to Make Mean Women Tiptoe:
  nominal `1920x1080`, generated `1920x1088`, Rap God good by operator review.
- Hemsworth + Rap God: bad by operator review.
- Chris Evans + Rap God: average by operator report.

## 2. Exact media identities

### Jude source

```text
/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-video.mp4
```

The source is approximately 8.44 seconds and `576x1024`. Standard H3 runs stage
the first `107` frames at 24 fps for a `4.458333` second output. Some runner
staging files are generically named `tom_holland_source_24fps.mp4`; in the Jude
run roots that is a runner filename, not a Tom Holland identity. Always use the
manifest's original `source` field.

### Canonical cleaned Rap God

The source derivative is:

```text
runs/ref2va_melband_clean_rap_god_20261213/rap_god_vocals_32k_mono.wav
```

It is approximately `4.040813` seconds, PCM16 mono, 32 kHz. The fixed H3
transport used in the matched diagnostic is:

```text
runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav
```

That transport is the canonical waveform prefix padded with digital silence to
exactly `4.450` seconds. SHA-256:

```text
2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6
```

Do not infer identity from a directory name. The Emily Rap God clip is a
different extracted audio and is not the failing canonical clip.

### Unclean Rap God

```text
/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-audio-55.1s-to-59.1s.wav
```

This is a different asset: stereo, 48 kHz, PCM16, exactly 4.000 seconds. It
must not be called the cleaned Rap God WAV. Its downloaded Jude outputs contain
90 frames / 3.75 seconds even though 4.0 seconds were staged. Do not claim that
missing final 0.25 seconds was tested; the cleaned 4.45-second case independently
fails, so the truncation is not the main explanation.

## 3. Fixed production contract

All current conclusions use the accepted dense native Ref2VA baseline unless a
run is explicitly marked Score Bias 2:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE;
- FP32 audio VAE;
- dense/default attention;
- VHS direct-load workflow with 32-aligned output;
- LipForcing mask and exact audio lock;
- 25 steps, `res_multistep`, simple scheduler, denoise `1.0`;
- seed `424242`;
- coupling `audio_strength=.05`, `reference_strength=.15`, blocks `25..49`;
- normalized residuals;
- energy gate enabled;
- reference subtraction steps `0..100`;
- no LoRA or acceleration adapter.

Baseline proof is a completed `run_manifest.json` with
`score_bias_enabled=false`.

Baseline worker:

```text
app:      modal-comfyui-h3-ref2va-persistent-v5
endpoint: https://support-13279--modal-comfyui-h3-ref2va-persistent-v5-com-3a1139.us-east.modal.run
client:   scripts/run_ref2va_persistent_baseline.py
```

## 4. Completed Jude run provenance

The following are completed persistent-worker cases. Every case has a saved
prompt request/response, completed history, downloaded MP4, and manifest.

| Case | Run root | Prompt ID | Mode | Verdict/status |
|---|---|---|---|---|
| Jude + cleaned Rap God | `runs/ref2va_jude_480p_rapgod_baseline_576x1024_20261216/` | `e9f73c9d-b13d-4e38-ad3a-f8ad40b99242` | baseline | very bad |
| Jude + cleaned Rap God | `runs/ref2va_jude_480p_rapgod_score_bias2_576x1024_20261216/` | `52cdf592-6f13-4ccd-a2c3-391999544e68` | Score Bias 2 | very bad; broader motion, no timing rescue |
| Jude + unclean Rap God | `runs/ref2va_jude_inputaudio_baseline_576x1024_20261216/` | `78f55e41-158f-4d1a-abb1-16e46705370a` | baseline | very bad; 90-frame download |
| Jude + unclean Rap God | `runs/ref2va_jude_inputaudio_score_bias2_576x1024_20261216/` | `6091efa7-8371-49be-b3ea-1c74c5753210` | Score Bias 2 | very bad; 90-frame download |
| Jude + cleaned Despacito | `runs/ref2va_jude_baseline_audio_batch_20261216/cases/jude_cleaned_despacito_baseline/` | `5835bf53-52f3-45fb-86e5-b4b240af2455` | baseline | good/very good by operator review |
| Jude + cleaned Despacito | `runs/ref2va_jude_voice_score_bias_batch_20261216/cases/jude_cleaned_despacito_score_bias2/` | `71bdf858-6c08-4747-88cd-852c6fda3731` | Score Bias 2 | comparison |
| Jude + Discord | `runs/ref2va_jude_baseline_audio_batch_20261216/cases/jude_discord_baseline/` | `384bb160-668d-4c0d-9481-9671728c6147` | baseline | good/very good by operator review |
| Jude + Discord | `runs/ref2va_jude_voice_score_bias_batch_20261216/cases/jude_discord_score_bias2/` | `84c8601c-819d-461d-a87e-574089af2428` | Score Bias 2 | comparison |
| Jude + Chris Evans fitted WAV | `runs/ref2va_jude_voice_score_bias_batch_20261216/cases/jude_chris_evans_baseline/` | `06533106-5f72-4906-8cbe-aa617a4f7bb7` | baseline | completed; no formal verdict |
| Jude + Chris Evans fitted WAV | `runs/ref2va_jude_voice_score_bias_batch_20261216/cases/jude_chris_evans_score_bias2/` | `e1b9c970-1b65-4e29-b562-55b0a6fbb5d3` | Score Bias 2 | comparison |
| Jude + DemoDay15 | `runs/ref2va_jude_voice_score_bias_batch_20261216/cases/jude_demoday15_baseline/` | `9260fa00-30df-449f-8e31-5fff22542896` | baseline | completed; no formal verdict |
| Jude + DemoDay15 | `runs/ref2va_jude_voice_score_bias_batch_20261216/cases/jude_demoday15_score_bias2/` | `7db3b44b-7165-47e6-bb80-1d3704bef3f3` | Score Bias 2 | comparison |
| Jude + Tom Holland Love2 | `runs/ref2va_jude_love2_baseline_persistent_20261217/` | `87302104-7861-48b9-a9fd-b9ad2bb2f67e` | baseline | completed; 4.45 s, 107 frames |
| Jude + Tom Holland Love2 | `runs/ref2va_jude_love2_chris_evans_score_bias2_20261217/cases/jude_tom_holland_love2_score_bias2/` | `19b663bb-d8c2-47b0-9a6d-9ac2efc9cf0a` | Score Bias 2 | comparison |
| Jude + supplied Chris Evans replacement M4A | `runs/ref2va_jude_chris_evans_replacement_m4a_baseline_persistent_20261217/` | `9e89b6a8-32c2-4e67-8b3a-e13629749d03` | baseline | completed; 4.416 s input, 106 staged frames |
| Jude + supplied Chris Evans replacement M4A | `runs/ref2va_jude_love2_chris_evans_score_bias2_20261217/cases/jude_chris_evans_replacement_m4a_score_bias2/` | `8e3cd57e-d25b-4cf3-9194-8cfd8f8d3a1c` | Score Bias 2 | comparison |

The alternate-audio ledgers are:

- `runs/ref2va_jude_baseline_audio_batch_20261216/README.md`;
- `runs/ref2va_jude_voice_score_bias_batch_20261216/`;
- `runs/ref2va_jude_inputaudio_comparison_20261216/README.md`.

## 5. Score Bias 2 configuration and result

Score Bias 2 is not a different checkpoint or a better trained model. It is an
experimental transport on the separate persistent worker:

```text
app:        modal-comfyui-h3-ref2va-score-bias
client:     scripts/run_ref2va_persistent_score_bias.py
bias:       2.0
time_scale: 8.0
manifest:   score_bias_enabled=true, bias=2.0, time_scale=8.0
```

It changes audio-key score emphasis in the experimental transport. It can make
mouth/aperture/teeth movement broader or stronger on difficult cases, but it
does not add phoneme recognition, timestamps, or a learned audio-to-mouth
adapter. On Jude Rap God it did not restore the first-two-second timing or
produce defensible word-level alignment. It is historical evidence only, never
the production path.

## 6. Controlled strength/reference/gate tests

The corrected sequential batch is:

```text
runs/ref2va_jude_clean_rapgod_coupling_batch_20261216_padded/
```

Same source/audio/576x1024/107-frame baseline; one changed coupling value per
case:

| Arm | Audio strength | Reference strength | Gate | Result |
|---|---:|---:|---|---|
| baseline | `.05` | `.15` | on | bad; strongest event/off-event contrast, not good lipsync |
| audio-up | `.10` | `.15` | on | more motion, weaker localization; no rescue |
| audio-stress | `.20` | `.15` | on | broad/generic motion; no rescue |
| reference-off | `.05` | `0` | on | conservative face; no timing rescue |
| reference-up | `.05` | `.30` | on | severe black mouth/teeth artifacts |
| reference stress | `.05` | `1.0` | on | blocky/mosaic lower-face collapse; hard failure |
| energy-gate off | `.05` | `.15` | off | visually close to baseline; no timing rescue |

Measured event-window mouth target-vs-silence MAE from the completed diagnostic
controls was:

| Arm | Event mouth target-vs-silence | Off-event mouth target-vs-silence | Event target-vs-source drift |
|---|---:|---:|---:|
| `.05/.15` | `15.4181` | `13.7960` | `17.1452` |
| `.10/.15` | `16.1204` | `15.3373` | `17.9156` |
| `.20/.15` | `17.1531` | `16.9699` | `19.0198` |

These are motion/localization diagnostics, not phoneme scores. They show that
raising audio strength increases motion and source-mouth drift without creating
better timing. Reference strength `1.0` damages the lower face. Reference `0`
and gate-off do not restore timing.

**Permanent decision:** do not repeat audio-strength, reference-strength,
energy-gate, or fixed Score Bias 2 sweeps for this failure.

Important provenance correction: the neutral-control manifests under
`runs/ref2va_jude_clean_rapgod_neutral_controls_20261216/` point to a generic
Tom-Holland-derived staged source rather than the original Jude source. They
are not valid same-source Jude neutral controls. Do not use them as proof of a
Jude neutral result.

## 7. Output-neutral four-way trace

Canonical trace report:

```text
runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md
```

The four completed target runs used the same cleaned Rap God transport, fixed
production baseline, seed `424242`, 107 frames, and `score_bias_enabled=false`:

| Case | Canvas | Prompt ID | Trace directory |
|---|---:|---|---|
| Titanic Leo | `576x576` | `c4ffbc38-236c-4b11-95cc-f575e94943cb` | `leo_576x576/trace/` |
| Jude | `576x1024` | `149b691c-10a7-4204-90eb-076fe618b992` | `jude_576x1024/trace/` |
| RDJ low | `1248x704` | `504c1eca-005b-4966-8836-60f54284233d` | `rdj_1248x704/trace/` |
| RDJ high | `1920x1088` | `6e32c28c-7242-428b-bb20-5699a377815d` | `rdj_1920x1088/trace/` |

Each trace has `manifest.json`, `summary.json`, `mask_diagnostics.json`,
`attention_metrics.csv`, `block_metrics.csv`, `coupling_metrics.csv`,
`frame_metrics.csv`, `step_metrics.csv`, and `report.md`.

### Early coupling and mask metrics

| Case | Early gate | Conditional mask weight | Masked audio RMS | Masked reference RMS | Cancellation ratio | Global mask mean / active fraction |
|---|---:|---:|---:|---:|---:|---:|
| Leo | `.9855` | `.8744` | `.9927` | `3.4492` | `.8119` | `.11234 / 13.44%` |
| Jude | `.9761` | `.8611` | `.9746` | `3.3331` | `.8113` | `.09385 / 11.36%` |
| RDJ low | `.9788` | `.8612` | `.9278` | `3.2490` | `.8127` | `.03408 / 4.11%` |
| RDJ high | `.9824` | `.8742` | `.9587` | `3.2639` | `.8083` | `.02979 / 3.58%` |

Interpretation: Jude has active editable rows and a nonzero audio-shaped
residual. There is no first-two-second gate blackout, missing audio lock, or
missing custom residual. RDJ low succeeds with even lower global mask coverage,
so global mask coverage alone is not the quality predictor.

### Packed-stream and attention evidence

The packed stream is conceptually:

```text
[Qwen text/vision | reference image/video | conditioning audio |
 target audio | target video]
```

Packed target-audio shares were:

| Case | Target video rows | Reference video rows | Audio rows | Target-audio share |
|---|---:|---:|---:|---:|
| Leo | `10,368` | `10,368` | `356` | `1.525%` |
| Jude | `18,432` | `18,432` | `356` | `.874%` |
| RDJ low | `27,456` | `27,456` | `356` | `.591%` |
| RDJ high | `65,280` | `32,256` | `356` | `.344%` |

At editable target-video queries, step-2 attention mass was:

| Case | Audio | Reference image | Target video | Text |
|---|---:|---:|---:|---:|
| Leo | `.00668` | `.15638` | `.69390` | `.13637` |
| Jude | `.00472` | `.16185` | `.69327` | `.13547` |
| RDJ low | `.00323` | `.16252` | `.67970` | `.15132` |
| RDJ high | `.00316` | `.11134` | `.76099` | `.12135` |

RDJ high has a concrete context-load signature: the target grid grows while
the native reference canvas remains capped, target-video self-attention rises,
and reference attention falls. That is a plausible RDJ contributor. It is not a
universal explanation because the three successful generated `1920x1088`
controls work and Jude fails with aligned grids.

Jude's late block-49 trajectory is also larger than Leo's:

| Case | Video trajectory RMS | Audio trajectory RMS | Reference trajectory RMS |
|---|---:|---:|---:|
| Leo | `1.222` | `1.001` | `1.346` |
| Jude | `1.545` | `1.047` | `1.673` |

This is whole-segment trajectory evidence, not a mouth-only or phoneme score.
It supports a source-conditioned trajectory/reference interaction but does not
identify the causal tensor.

### What the trace does not prove

- It is not a phoneme recognizer or phoneme-to-frame score.
- It does not prove the LipForcing mask is misplaced on Jude.
- It does not prove the custom reference residual alone causes the failure.
- It does not compare Jude + Rap God against Jude + a known-good audio with the
  same output-neutral instrumentation.
- It does not establish a current-baseline fix.

The older strict Leo/Jude trace at
`runs/ref2va_rapgod_trace_leo_vs_jude_20261216/` is useful provenance, but it
deliberately did not capture full cross-stream attention. Do not overstate it.

## 8. Architecture-level interpretation

Qwen3VL is loaded for reference/video and text conditioning. It is not a
phoneme recognizer and the current graph exposes no explicit phoneme alignment
or mouth-landmark supervision. H3 receives audio-VAE latent rows in the packed
DiT attention system and must learn the mapping from audio context plus
source-conditioned visual queries to mouth motion.

The current coupling node is an amplitude heuristic on editable target-video
rows, conceptually:

```text
editable target rows = native attention output
                     + audio_strength * gated(normalized audio residual)
                     - reference_strength * normalized moving-reference residual
```

Therefore:

- `audio_strength` changes residual amplitude, not phoneme recognition;
- `reference_strength` changes subtraction/passthrough balance, not timing;
- the energy gate changes temporal emphasis after the residual is computed;
- Score Bias 2 changes experimental audio-key score emphasis, not the learned
  representation or alignment signal.

The most defensible unresolved mechanism is that the audio latent sequence,
source/reference visual state, editable mask rows, and denoising trajectory
interact differently across pairs. The exact location could be native audio-key
selection, source/reference competition, lower-face latent trajectory, or the
post-attention residual design. Current evidence does not distinguish them.

## 9. Causal conclusion: proven versus unresolved

### Proven or strongly supported

1. The failure is pair/context dependent, not a blank output or random worker
   failure.
2. Audio transport, exact audio lock, early gate state, and custom residual
   presence are normal in the four traced cases.
3. Jude can lip-sync other audio identities, so Jude is not globally unusable.
4. Canonical Rap God can work on Leo, RDJ low, and the three high-resolution
   controls, so Rap God is not globally unusable.
5. RDJ high has a measured target/reference packed-grid asymmetry and attention
   shift relative to RDJ low.
6. Current strength/reference/gate controls change amplitude, drift, or damage,
   but do not recover word timing.

### Not proven

1. A single Jude mask-placement error.
2. A universal resolution limit.
3. A universal Rap God/audio preprocessing defect.
4. A specific Qwen vision failure.
5. A specific attention head, block, timestep, or tensor as the root cause.
6. Any current-baseline fix.

The correct engineering label is **source–audio–context interaction with an
unresolved learned-conditioning mechanism**. “Source-conditioned learned
mapping failure” may be used as a hypothesis label only, never as a confirmed
microscopic root cause.

## 10. Permanent no-repeat lock

Do not repeat blind tests of:

- audio strength;
- reference strength;
- energy gate on/off;
- audio routing/window variants;
- arbitrary block/step schedules;
- fixed Score Bias 2;
- generic resolution sweeps;
- LoRA, VAE, attention-backend, or mask-geometry changes.

The previous controlled evidence already showed no timing rescue and, at high
reference strength, lower-face damage. Preserve the accepted `.05/.15` dense
baseline as the control/regression reference. Ordinary future output uses the
fixed Score Bias 2 plus AlignRestore lane documented in
`REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`.

No future agent may claim the root cause is solved from filenames, elapsed
time, queued prompts, aggregate mouth MAE, or a plausible graph. Require a
completed history, downloaded output, exact input/audio provenance, and direct
trace files for any new engineering claim.

## 11. Only acceptable reopening path

If the operator explicitly reopens the investigation, the next test must be a
genuinely different, falsifiable mechanism—not another scalar sweep. The most
defensible options are:

- same-source Jude target/neutral instrumentation with valid Jude source paths;
- native editable-query audio-key mass/time plus audio/reference residual
  vectors at the same mouth rows;
- a new trained/matching phoneme or landmark-conditioned audio adapter.

Keep checkpoint, VAE, attention backend, seed, sampler, mask, resolution, and
production graph fixed unless the new hypothesis explicitly isolates one of
them. Accept a candidate only if it improves event-localized mouth timing on
Jude and RDJ high while preserving matched-neutral identity, upper-face,
background, lower-face texture, and source drift.

## 12. Direct artifact index

Read these in order:

1. This file: canonical paste-ready conclusion and interpretation lock.
2. `runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md`: full trace
   report, metric definitions, packed-row analysis, and retrieved outputs.
3. `runs/ref2va_jude_clean_rapgod_coupling_batch_20261216_padded/README.md`:
   strength/reference/gate matrix and visual/MAE verdicts.
4. `runs/ref2va_jude_inputaudio_comparison_20261216/README.md`: unclean Rap
   God provenance and the 3.75-second output discrepancy.
5. `runs/ref2va_jude_baseline_audio_batch_20261216/README.md`: cleaned
   Despacito and Discord baseline controls.
6. `ComfyUI-H3-LipSync-Lab/docs/REF2VA_PERSISTENT_MODAL_WORKERS_AND_JUDE_CASE_2026-12-16.md`:
   worker contract and permanent no-repeat lock.
7. `ComfyUI-H3-LipSync-Lab/docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`:
   current execution restrictions.

Trace CSV/JSON files are inside each case's `trace/` directory under the root
diagnostic run. The diagnostic MP4 copies for direct review are under
`runs/ref2va_rapgod_root_cause_diagnostic_20261216/outputs/`.
