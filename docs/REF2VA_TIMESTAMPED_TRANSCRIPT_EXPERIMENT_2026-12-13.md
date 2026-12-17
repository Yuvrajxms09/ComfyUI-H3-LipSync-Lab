# Ref2VA Timestamped-Transcript Experiment

Status: **CLOSED — no further test authorized.** A manually timed V4-style
prompt probe completed using the correct timestamped transcript for the exact
input WAV. It was rejected because it produced generic motion and no
demonstrated lipsync gain. No separate transcript run is authorized. See
`REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`.

This document preserves the hypothesis and the reason it was considered, but
it is no longer an execution authorization. The current-weight text-conditioning
branch is closed; it must not be reopened by changing transcript wording,
timestamps, ASR, segmentation, or prompt format.

## Hypothesis

The native Ref2VA path receives the exact WAV, but the historical text prompt
contains no words or explicit timing. Appending a verified word- or
short-phrase-level transcript with audio timestamps may give the joint H3
transformer extra phonetic and temporal context, improving event-localized
lip, teeth, and jaw articulation.

The competing possibility is that H3 already receives the useful timing from
the audio latent and timestamp tokens are ignored, compete with audio
conditioning, or introduce a second inaccurate clock. In that case the
transcript will produce no improvement or cause generic, early, or late mouth
motion.

This is one falsifiable test. It is not permission to sweep transcript
formats, wording, timestamp precision, prompt strength, or audio settings.

## Historical prompt being extended

The accepted production graphs use one identical text prompt in the
`PrimitiveStringMultiline` node titled `Input Text (Prompt)`. It feeds
`MiniMaxH3ReferenceToVideo` and then `MiniMaxH3AddGuide` as positive
conditioning. The exact historical prompt is recorded in the final audit and
in the saved historical graphs. Preserve it verbatim and append only the new
transcript section.

Do not rewrite the existing instructions, add actor names, add a transcript to
a negative prompt, or replace the exact WAV with synthesized speech. The
prompt is context; the WAV remains the source of the actual voice and timing.

## Transcript preparation requirements

The transcript must be derived from the exact input WAV used by the run. It
must not be invented from memory, captions from another upload, or a different
take. Before GPU execution:

1. Produce a word- or short-phrase-level transcript from the exact WAV.
2. Verify every word against the audio manually or with a second independent
   check.
3. Record start and end times from the WAV beginning to at least 10 ms
   precision.
4. Preserve pauses and uncertain regions explicitly; never silently shift a
   word to fit a video frame.
5. Confirm the transcript ends within the 4.0-second DemoDay15 audio and does
   not describe the visual source video instead of the supplied speech.
6. Save the transcript, source WAV hash, and generation/verification method in
   the dated run directory before queuing anything.

The first valid test remains the correct Hemsworth portrait + DemoDay15 contract because
it has a verified accepted baseline and a completed direct comparison:

- source: `hemsworth_448x864_107f.mp4`, 448x864, 24 fps, 107 frames;
- audio: `demoday15_first4s_32k_mono.wav`, PCM16 mono, 32000 Hz, 4.0 seconds;
- source SHA256: `821c5b4dd7165bf55333545a24d3391d2394cacd5615aebea14cde183b2f5a3b`;
- audio SHA256: `3803118cde9c77ef16277729e3b98b05eb55144cc8d641fbd05bd6c43de473a0`.

## Exact prompt change

Append one section after the existing `non_diegetic_music` section:

`timestamped_transcript:`

`The following transcript is aligned to the supplied speech audio. Use it as`

`phonetic and timing context only. The supplied WAV remains the exact source`

`of the voice, timing, and final soundtrack.`

Then add verified rows in one fixed format, for example:

`[00:00.000-00:00.000] "<verified words>"`

The placeholder row is documentation syntax only and must never be sent to
the model. Use `MM:SS.mmm` timestamps with half-open `[start-end)` intervals.
Prefer short phrases or words that fit the audio. Do not create multiple
segmentation variants, add phoneme symbols, add frame numbers, or add an
invented phoneme-to-viseme dictionary.

The transcript text is the only changed conditioning input. The exact audio
still enters `MiniMaxH3AddGuide`, `MiniMaxH3ExactAudioLock`, and the final
video soundtrack exactly as before.

## Minimal falsifiable execution

Use a new dated run root and keep the accepted dense baseline fixed:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- 25 steps, `res_multistep`, `simple`, denoise 1.0;
- seed `424242`;
- LipForcing mask and exact audio lock;
- audio `.05`, reference `.15`, normalized residuals;
- blocks `25..49`, energy gate enabled, reference subtraction `0..100`;
- no score bias, LoRA, or acceleration adapter.

The smallest clean comparison is:

- transcript target: exact DemoDay15 WAV plus verified timestamped transcript;
- transcript neutral: same transcript prompt, same seed/source, but the
  established empty-audio neutral control;
- archived accepted baseline target: existing byte-verified baseline for direct
  visual and metric comparison.

Do not run only a transcript target. The transcript neutral is required to
detect text-induced generic mouth motion. Do not use the previous score-bias
target or score-bias neutral as the baseline; that would confound the text
change with the score operation.

Before queuing, follow
`MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`. Do not restart the worker or
change the CUDA/Torch image. Require `/system_stats`, `/queue`, and
`/object_info`, then verify that the graph differs only in node 138's prompt
value.

## Measurements and acceptance gates

Use the existing exact-WAV event protocol: PCM16 WAV, 20-ms RMS, 10-ms hop,
five local maxima separated by at least 0.35 seconds, onset threshold
`max(max_rms*0.12, 0.002)`, frame mapping `round(time*24)`, and nine-frame
windows covering +/-4 frames. The known DemoDay15 event frames are
`8,18,32,44,59`; recompute and record them from the transcript-test WAV.

Measure target versus archived baseline, transcript target versus transcript
neutral, event versus off-event mouth change, target/source and neutral/source
drift, upper-face/background drift, and normal-speed plus event-window review
of identity, framing, beard, cheeks, lip contour, aperture, teeth, tongue, and
dark-mouth texture.

The transcript arm succeeds only if it improves event-localized articulation
over the accepted baseline while transcript neutral remains source-like,
off-event motion does not expand broadly, upper-face/background drift remains
stable, and mouth texture is not degraded.

Hard failure conditions are:

- transcript target is no better than baseline at events;
- target motion becomes broad or generic off-event;
- transcript neutral develops comparable speech-like openings;
- events become early, late, or smeared against the WAV;
- teeth, tongue, beard, cheeks, lip contour, or dark-mouth texture degrade;
- identity, upper-face, background, or framing drift increases materially;
- any live runtime, schema, or source validation fails.

If it fails, close the timestamped-transcript branch. Do not follow with
alternate wording, timestamp precision, ASR model, segmentation, transcript
window, or strength sweeps.

## Decision status

The manually timestamped prompt probe is the final transcript-related artifact
for this current-weight investigation. It used the correct transcript for the
exact input audio and is rejected solely because it did not improve lipsync and
introduced generic-motion/regression risk. Treat the transcript branch as
closed. The accepted dense Ref2VA baseline remains the production reference; a
future transcript attempt requires an explicit scope change and new learned
conditioning/model justification. The dense baseline is the control/regression
reference; it is not the current ordinary-output selection.
