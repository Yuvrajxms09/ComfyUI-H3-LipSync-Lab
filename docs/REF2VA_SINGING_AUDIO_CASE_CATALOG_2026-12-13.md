# Ref2VA singing/rap input catalog

Date: 2026-12-13

The workspace input package is stored at:

`runs/ref2va_singing_audio_source_catalog_20261213/`

It contains byte-preserving copies of:

- the RDJ Iron Man speaking close-up;
- the accepted Hemsworth portrait source;
- the Titanic Leo acceptance-gate source;
- the historical Tom Holland controlled source;
- `dspacito.wav`;
- `output (8)_extracted.wav`;
- `rap_goddd.mp3`;
- `umbrella_00m20_00m25.wav`.

The local catalog `README.md` and `manifest.json` record the original paths,
copy paths, SHA256 hashes, duration, resolution, frame rate, sample rate, and
channels. The catalog copies were verified byte-for-byte against the original
workspace assets.

## RDJ source

The preferred RDJ candidate is:

`lipsync/Iron Man： Truth is, I am Iron Man - Ace (1080p, h264).mp4`

It is a 5.679-second, 1920x1080, 29.97-fps speaking close-up with embedded
44.1-kHz stereo AAC. It is not yet normalized to the accepted 24-fps H3 source
contract. A future RDJ run must explicitly prepare and record the crop,
duration, frame count, and audio-lock behavior before Modal inference; do not
silently substitute it into the Hemsworth graph.

## Singing/rap evaluation boundary

The four new audios are a separate singing/rap evaluation set, not ordinary
speech acceptance cases. Evaluate sustained vowels, held notes, rapid
syllables, consonant timing, instrumental gaps, mouth aperture, jaw motion,
teeth/tongue, beard or cheek preservation, and dark-mouth texture separately.
Large rhythmic mouth openings alone are not evidence of better lipsync.

The first authorized singing test should use one fixed source and one fixed
audio, the accepted dense Ref2VA settings, and the existing exact-audio
event-sheet protocol. For routine target generation, use target only; add a
same-seed neutral control only when making a causal/engineering claim or when
explicitly requested. Do not launch a full source/audio matrix or
strength/prompt sweep merely because these assets are catalogued. Keep every
singing/rap verdict separate from the ordinary-speech baseline and from the
rejected V4 prompt probe.

## Completed Tom Holland baseline set

The four requested stress cases were run on the correct short Tom Holland
source `tom_holland_576x320_107f.mp4` (576x320, 24 fps, 107 frames,
4.458008 seconds) using the accepted dense Ref2VA baseline. This was not a
score-bias run: the existing Modal runner used its identity implementation and
recorded `score_bias_enabled=false`, `bias=0.0`, and `time_scale=0.0` in every
case. The fixed baseline remained official Ref2VA, FP16 video VAE, FP32 audio
VAE, dense attention, 25-step `res_multistep/simple`, seed 424242, LipForcing,
exact audio lock, coupling `.05/.15`, blocks `25..49`, energy gate on, global
routing, and reference subtraction steps `0..100`.

The original files were not silently forced through the graph. Exact Audio
Lock uses `overflow_policy=error` against a 4.450-second H3 audio timeline, so
the three overlong files were converted to first-4.450-second H3-fit
derivatives. Rap Goddd is 4.040783 seconds and was used unchanged. Original
files remain byte-preserved in the workspace catalog.

| Case | Modal audio | Target prompt | Neutral prompt | Target output |
|---|---|---|---|---|
| Output (8) extracted | `output_8_extracted_first_4p45s.wav` | `0f325d69-05e6-443a-b7c9-40af99c9961d` | `3a199a6c-8af1-49d8-866b-04761f23ba58` | `runs/ref2va_tom_holland_singing_baseline_20261213_output_8_extracted_fit445_transport2/score_bias/target.mp4` |
| Umbrella | `umbrella_00m20_00m25_first_4p45s.wav` | `1c3adf94-55e3-4699-b7ac-ade0ff74bdef` | `2a186dfd-f455-4bd3-b09e-d6ab4934e991` | `runs/ref2va_tom_holland_singing_baseline_20261213_umbrella_00m20_00m25_fit445_transport2/score_bias/target.mp4` |
| Despacito | `dspacito_first_4p45s.wav` | `85fda1ba-7d0b-4223-bf59-91f8fcd97a75` | `729a9995-d419-4e5f-b3f6-728aaa32b2d4` | `runs/ref2va_tom_holland_singing_baseline_20261213_dspacito_fit445_transport2/score_bias/target.mp4` |
| Rap Goddd | `rap_goddd.mp3` | `7aee6182-4682-4d92-ba86-a8800c0abd7d` | `b45cce09-0000-46a9-a27f-872efc68f0d1` | `runs/ref2va_tom_holland_singing_baseline_20261213_rap_goddd_fit445_transport2/score_bias/target.mp4` |

All target and neutral outputs completed at 576x320, 24 fps, 107 frames, and
4.458333 seconds. Landscape-crop whole-video target-neutral mouth MAE was
8.098 (Output 8), 8.312 (Umbrella), 8.413 (Despacito), and 8.583 (Rap God).
Upper-face MAE stayed 2.361–2.451 and background MAE 2.421–2.447. These
numbers confirm audio-dependent lower-face differences relative to the
neutral controls, but they are not phoneme or singing-quality scores. The
operator visually reviewed the outputs as looking good; no case is promoted
as a new production-quality acceptance reference from MAE alone.

Full run provenance, event sheets, metrics, hashes, audio-duration handling,
and the failed overlong-input diagnostic are in the workspace run README:
`runs/ref2va_tom_holland_singing_baseline_20261213/README.md`.

## Neutral-control policy after this set

The neutral arm is a diagnostic, not a production deliverable. For ordinary
user-requested target renders and singing/rap characterization renders, use
the target-only Modal arm by default to avoid doubling GPU cost. Run a neutral
control only when testing a behavior-changing patch, making a causal or
audio-specific engineering claim, or when the operator explicitly requests
one. The target-only switch and exact Modal invocation are documented in
`docs/REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`.
