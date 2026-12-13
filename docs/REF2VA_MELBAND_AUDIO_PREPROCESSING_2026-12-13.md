# Ref2VA MelBandRoFormer audio-preprocessing result

Date: 2026-12-13

## Decision

MelBandRoFormer vocal separation is now a documented, optional preprocessing
step for music and rap inputs. It is not a change to the native Ref2VA graph,
not a score-bias mechanism, and not a new model path.

The result is confirmed on the Tom Holland + Rap God case: the cleaned-vocal
baseline is visibly preferred to the byte-identical raw-audio baseline. The
improvement is cleaner mouth aperture transitions, more decisive closures, and
less smeared or generic lower-face motion while identity, framing, upper face,
background, teeth, and mouth texture remain stable.

This does not justify the blanket statement that every MelBand-cleaned audio
will improve every source. The Hemsworth + DemoDay15 cleaned run completed,
but matched-frame review is currently a near-tie rather than a second clear
win. It is therefore recorded as a completed test and a useful output, not as
proof of a universal improvement.

## Separation boundary

MelBandRoFormer runs in a separate ComfyUI audio-only graph. The production
H3 graph is not modified and does not contain MelBand nodes.

The Modal setup is the established H3 setup:

- profile: `yuvrajsinghspd09`;
- Volume: `hf-hub-cache-ref2va-lipsync`;
- GPU: `RTX-PRO-6000`;
- ComfyUI: `0.39.0`;
- Torch: `2.10.0+cu130`;
- model: `Kijai/MelBandRoFormer_comfy/MelBandRoformer_fp16.safetensors`;
- standalone runner: `modal-comfyui/scripts/run_melband_audio_clean.py`.

The separator returns 44.1 kHz stereo FLAC. Before H3, the result is converted
to mono PCM16 at 32 kHz. The audio start is preserved. Overlong input is
trimmed at the exact H3 boundary; short output is padded only at the tail.
There is no time-stretching, looping, or prompt/workflow change.

For the 4.45-second H3 target timeline, the exact audio length is 142,400
samples at 32 kHz. Trim after resampling, not before:

```text
aresample=32000,atrim=end_sample=142400,asetpts=N/SR/TB
```

## Completed evidence

### Tom Holland + Rap God

- raw baseline supplied by the operator:
  `/Users/yuvraj/Downloads/tom-holland-rap-god-baseline (1).mp4`;
- the supplied file is byte-identical to the archived raw baseline at
  `runs/ref2va_score_bias_selection_20261213_tom_holland_rap_god/score_bias/baseline_target.mp4`;
- cleaned audio:
  `runs/ref2va_melband_clean_rap_god_20261213/rap_god_vocals_32k_mono.wav`;
- cleaned baseline:
  `runs/ref2va_new_modal_account_melband_tom_holland_rap_god_20261213/score_bias/baseline_target.mp4`;
- side-by-side:
  `runs/ref2va_new_modal_account_melband_tom_holland_rap_god_20261213/comparison/old_baseline_left__new_melband_right.mp4`;
- assessment:
  `runs/ref2va_new_modal_account_melband_tom_holland_rap_god_20261213/comparison/ASSESSMENT.md`.

Both renders use the same 576x320, 24 fps, 107-frame source, seed, sampler,
25-step dense Ref2VA baseline, LipForcing mask, exact audio lock, and accepted
`.05/.15` coupling. The changed variable is the audio signal: raw Rap God
versus the MelBand vocal stem. No score-bias arm was active in the cleaned run.

### Hemsworth + DemoDay15

- source: `hemsworth_448x864_107f.mp4`, 448x864, 24 fps, 107 frames;
- original audio: `lipsync/demoday15.mp3`;
- cleaned audio:
  `runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav`;
- cleaned baseline:
  `runs/ref2va_new_modal_account_melband_hemsworth_demoday15_20261213_retry_exact445/score_bias/baseline_target.mp4`;
- raw baseline:
  `runs/ref2va_score_bias_selection_20261213_hemsworth_demoday15/score_bias/baseline_target.mp4`;
- side-by-side:
  `runs/ref2va_new_modal_account_melband_hemsworth_demoday15_20261213_retry_exact445/comparison/raw_demoday_left__clean_melband_right.mp4`;
- matched-frame sheet:
  `runs/ref2va_new_modal_account_melband_hemsworth_demoday15_20261213_retry_exact445/comparison/demoday_mouth_raw_left_clean_right_contact.jpg`.

The first attempt is preserved at
`runs/ref2va_new_modal_account_melband_hemsworth_demoday15_20261213/`. It
failed before denoising because the generated WAV was 142,667 samples while
the graph required 142,400. The retry used the exact 4.45-second trim and
completed successfully. This was an audio-contract correction, not a model or
workflow change.

## Operating rule

For a new music or rap case, keep the raw-audio baseline available, run the
standalone MelBand preprocessor once, convert the stem to the exact H3 audio
contract, and run one target-only native Ref2VA render. Compare raw versus
cleaned with the source, seed, graph, and resolution fixed. Promote the cleaned
version only when the visual review shows better event-localized articulation
without identity, upper-face, beard, teeth, tongue, dark-mouth, or background
regression.

Do not call this a score-bias result. Do not add MelBand nodes to the H3
workflow. Do not infer a universal gain from the Rap God case alone, and do
not spend a neutral-control render on a routine target output unless making a
new causal engineering claim.
