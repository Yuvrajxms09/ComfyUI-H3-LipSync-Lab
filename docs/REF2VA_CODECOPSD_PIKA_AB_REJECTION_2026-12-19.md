# Ref2VA CodecOPSD/Pika A/B decision — 2026-12-19

## Decision

The isolated CodecOPSD experiment is rejected for the current lipsync lane.
The operator reviewed the completed outputs and found no lipsync improvement
and bad output quality for both configurations:

1. **CodecOPSD Standard + CodecOPSD reference-row LoRA, 25 steps**.
2. **Pika H3 Flex six-NFE + CodecOPSD Standard + CodecOPSD LoRA**.

Do not rerun either configuration without an explicit scope change. The
CodecOPSD experiment was isolated from production; it did not modify the
approved workflow or production Modal deployment. Seven renders completed.
The planned RDJ + Despacito Pika-plus-CodecOPSD arm was intentionally not
started after the rejection.

## Preferred speed/quality candidate

The earlier **Pika H3 Flex six-NFE workflow without CodecOPSD** remains the
best observed balance of speed and quality. These are target-only outputs from
that workflow, not CodecOPSD outputs:

| Case | Local output | Video contract | Recorded elapsed time |
| --- | --- | --- | ---: |
| RDJ + Despacito | `runs/ref2va_pika_flex6_rdj1080_jude_20261219/rdj_1080p_despacito/output/pika_flex6_target_01.mp4` | 1920x1088, 24 FPS, 107 frames, 4.458333 s | 422.8 s |
| RDJ + Discord | `runs/ref2va_pika_flex6_rdj1080_jude_20261219/rdj_1080p_discord/output/pika_flex6_target_01.mp4` | 1920x1088, 24 FPS, 107 frames, 4.458333 s | 388.7 s |
| RDJ + Rap God | `runs/ref2va_pika_flex6_rdj1080_jude_20261219/rdj_1080p_rapgod/output/pika_flex6_target_01.mp4` | 1920x1088, 24 FPS, 97 frames, 4.041667 s | 389.3 s |
| Jude Bellingham + Rap God | `runs/ref2va_pika_flex6_rdj1080_jude_20261219/jude_bellingham_rapgod/output/pika_flex6_target_01.mp4` | 576x1024, 24 FPS, 97 frames, 4.041667 s | 101.4 s |
| Jude Bellingham + Despacito | `runs/ref2va_pika_flex6_rdj1080_jude_20261219/jude_bellingham_despacito/output/pika_flex6_target_01.mp4` | 576x1024, 24 FPS, 107 frames, 4.458333 s | 102.0 s |

All five files were independently verified as MP4 video outputs at native 24
FPS. The elapsed times are the previously recorded run times and should not be
confused with media duration.

## Production boundary

This preference does not promote Pika to production. The production contract
remains the dense native Ref2VA lane:

- 25 steps, `res_multistep/simple`, seed `424242`;
- fixed LipForcing mask and exact audio lock;
- Score Bias `2.0`, time scale `8.0`, coupling `.05/.15`, blocks `25..49`;
- MelBand conditioning and notebook-parity AlignRestore;
- native 24 FPS; no LoRA or acceleration adapter.

If reopened, the only valid next test is a matched A/B between the no-CodecOPSD
Pika six-NFE candidate and this fixed lane, changing only the Pika six-NFE
bundle and requiring completed history, downloaded output, visual lipsync,
mouth/teeth texture, identity, audio timing, FPS, duration, mask, and
postprocess parity.
