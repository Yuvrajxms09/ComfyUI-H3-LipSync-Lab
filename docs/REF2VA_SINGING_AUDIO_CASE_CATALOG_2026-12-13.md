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
- the newly requested `14s_love2.mp3` source, which remains at its original
  workspace path and is recorded below for the historical, now-closed
  comparison matrix.

The local catalog `README.md` and `manifest.json` record the original paths,
copy paths, SHA256 hashes, duration, resolution, frame rate, sample rate, and
channels. The catalog copies were verified byte-for-byte against the original
workspace assets.

The remote repository stores this inventory and provenance, not the large
video/audio binaries. The canonical workspace copies and hashes are:

### Video inputs

| Label | Workspace catalog copy | Geometry / duration | SHA256 |
|---|---|---|---|
| RDJ Iron Man quote | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/videos/rdj_iron_man_quote_5p68s_1080p.mp4` | 1920x1080, 29.97 fps, 5.679 s, embedded AAC stereo | `a53407eb9d617ceeba272a0a789eb52ad3ec8be558ab6156c853305da9e83a24` |
| Hemsworth portrait | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/videos/hemsworth_448x864_107f.mp4` | 448x864, 24 fps, 107 frames, 4.458 s, silent | `821c5b4dd7165bf55333545a24d3391d2394cacd5615aebea14cde183b2f5a3b` |
| Titanic Leo | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/videos/titanic_leo_576x576_107f.mp4` | 576x576, 24 fps, 4.500 s, embedded AAC | `26341246f805edbd1d73dbcdfb6f3e0e101c21fdb91cbd9d7eac0347697b9455` |
| Tom Holland | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/videos/tom_holland_576x320_107f.mp4` | 576x320, 24 fps, 107 frames, 4.458 s, silent | `63494db70d2b691e88f4be1b454501a5d28f5f8a503f5a385fa494beb8b4ba74` |

### Singing/rap audio inputs

| Label | Workspace catalog copy | Format / duration | SHA256 |
|---|---|---|---|
| Despacito | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/audios/dspacito.wav` | PCM16 stereo, 44.1 kHz, 10.000 s | `e34faa99a15002d3b9744c16168834fad87e65d9b23dd0bd1fc90cf179feff10` |
| Extracted output 8 | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/audios/output_8_extracted.wav` | PCM16 stereo, 44.1 kHz, 5.178 s | `b5261dad65ec17fb65593d9d4a0753550bd6bd43867ebc043ab8f50542670c58` |
| Rap God | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/audios/rap_goddd.mp3` | MP3 stereo, 48 kHz, 4.041 s | `c82ea3bd7bb5a58e9db8e2c87bfff908c33befa9c86aff89b658131c8b9f07fc` |
| Umbrella excerpt | `runs/ref2va_singing_audio_source_catalog_20261213/inputs/audios/umbrella_00m20_00m25.wav` | PCM16 stereo, 48 kHz, 5.000 s | `6e2d8b37120e5e87a5dd6a3f20e6c990ed3dfbcf95337e308bf66364bfd90979` |
| 14s Love2 | `lipsync/14s_love2.mp3` | MP3 mono, 44.1 kHz, 14.446 s; original workspace path, not duplicated into the catalog package | `dde99f526b0bd9b36ce25ffe029b2ff7e859aca43c0587ce25620ca0af6a034e` |

## RDJ source

The preferred RDJ candidate is:

`lipsync/Iron Man： Truth is, I am Iron Man - Ace (1080p, h264).mp4`

It is a 5.679-second, 1920x1080, 29.97-fps speaking close-up with embedded
44.1-kHz stereo AAC. The source remains native and unmodified in the prepared
selection package. The future graph sets only the output resolution to
`960x544`; it must not resize, crop, or retime this source file before loading.
The fitted Despacito audio and native source hash are recorded in
`runs/ref2va_score_bias_selection_inputs_20261213/manifest.json`.

## Singing/rap evaluation boundary

The four new audios are a separate singing/rap evaluation set, not ordinary
speech acceptance cases. Evaluate sustained vowels, held notes, rapid
syllables, consonant timing, instrumental gaps, mouth aperture, jaw motion,
teeth/tongue, beard or cheek preservation, and dark-mouth texture separately.
Large rhythmic mouth openings alone are not evidence of better lipsync.

The first characterization set is complete: one fixed Tom Holland source was
run with each of the four audios under the accepted native Ref2VA settings and
the existing exact-audio event-sheet protocol. For routine target generation,
use the selected Score Bias 2 plus AlignRestore lane; use the dense baseline
only for an explicit control. Add a same-seed neutral control only when making
a causal/engineering claim or when explicitly requested. Do not launch a full
source/audio matrix or strength/prompt sweep merely because these assets are
catalogued. Keep every singing/rap verdict separate from the ordinary-speech
baseline and from the rejected V4 prompt probe.

### MelBandRoFormer preprocessing result

The standalone audio-cleaning result is recorded in
[`REF2VA_MELBAND_AUDIO_PREPROCESSING_2026-12-13.md`](REF2VA_MELBAND_AUDIO_PREPROCESSING_2026-12-13.md).
Tom Holland + Rap God is the first confirmed positive: the cleaned-vocal
baseline was visually preferred to the raw-audio baseline with the native H3
workflow fixed. Hemsworth + DemoDay15 completed as a second cleaned-audio
target, but its matched-frame review was a near-tie. Future agents must use
the qualified statement “MelBand can improve usable vocal conditioning on
music/rap inputs,” not a universal claim.

The preprocessor runs separately from H3. Its output must be resampled to
32 kHz mono PCM16 and fitted after resampling to the exact H3 target timeline;
for the 4.45-second contract, use exactly 142,400 samples. Keep the raw input,
cleaned stem, graph, and both output paths together in the dated run root.

## Canonical historical speech-audio pool

These are the already-used regression and acceptance audio assets. They are
distinct from the four new singing/rap files and must not be mixed into a
singing-case verdict.

| Label | Workspace input | Format / duration | SHA256 |
|---|---|---|---|
| DemoDay15 | `runs/cloud_h3_hemsworth_high_quality_audio_batch_20261211/inputs/demoday15_first4s_32k_mono.wav` | PCM16 mono, 32 kHz, 4.000 s | `3803118cde9c77ef16277729e3b98b05eb55144cc8d641fbd05bd6c43de473a0` |
| Chris Evans | `runs/cloud_h3_hemsworth_high_quality_audio_batch_20261211/inputs/chris_evans_first4s_32k_mono.wav` | PCM16 mono, 32 kHz, 4.000 s | `2dd99c69f6a6462004bf6a804141f69206d5a6787093ac2fbb208f3333f1028d` |
| Tom Cruise | `runs/cloud_h3_hemsworth_high_quality_audio_batch_20261211/inputs/tom_cruise_first4s_32k_mono.wav` | PCM16 mono, 32 kHz, 4.000 s | `2c1f1ac9a31f4d723b50bf97741543466a5830bbb1ff979f935ea7f6d2f50580` |
| Emily Rap God H3-fit | `runs/cloud_h3_hemsworth_halfres_emily_rap_20261211/inputs/emily_rap_god_4s_32k_mono_h3fit.wav` | PCM16 mono, 32 kHz, 4.450 s | `5acfa19024153b62e7567981e94fbd745b66ae050eb1bb1f33f98bf0f0f66a90` |

The same DemoDay15, Chris Evans, and Tom Cruise bytes also appear under the
Titanic 4-second input package with different filenames. They are duplicate
content, not new audio performances; verify hashes before treating a file as a
new case.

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

## Closed historical 10-render baseline/score-bias matrix

The operator had confirmed five source/audio pairs for a comparison that is now
closed and rejected. It must not be re-queued. The exact historical pair
mapping, RDJ `960x544` preparation, audio fitting rules, and recorded result
are in
`docs/REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md`.

Future ordinary renders use only the fixed persistent Score Bias 2 plus
AlignRestore lane. The dense baseline remains available for explicit controls;
the old identity-wrapper and baseline-via-score-bias transports are not
permitted for new runs.

## Neutral-control policy after this set

The neutral arm is a diagnostic, not a production deliverable. For ordinary
user-requested target renders and singing/rap characterization renders, use
the target-only Modal arm by default to avoid doubling GPU cost. Run a neutral
control only when testing a behavior-changing patch, making a causal or
audio-specific engineering claim, or when the operator explicitly requests
one. The selected target-only procedure is documented in
`docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`; the
baseline-only runbook remains a control reference.
