# Ref2VA V4-style prompt probe — Hemsworth portrait

Date: 2026-12-13

Status: **REJECTED**. The enhanced outputs are not production improvements:
they add generic mouth motion without better audio-conditioned timing and show
regression risk versus the accepted dense baseline. They are also not accepted
as the corrected timestamped-transcript experiment because the prompt timings
were not verified against the exact WAV before inference.

## Purpose

This run tested the two V4-style video prompts requested for the correct
Hemsworth portrait with the existing accepted dense Ref2VA settings. It tested
whether a short timestamped speech description could improve mouth timing
without changing the H3 tensor path.

The existing score-bias Modal runner was reused only for its validated image,
Volume, API setup, and target/neutral orchestration. The injected implementation
was `score_bias_identity.py`; `bias_config.json` records `bias: 0.0`,
`time_scale: 0.0`, and `score_bias_enabled: false`. No pre-softmax score bias
was active in either run.

## Fixed production contract

- source: `hemsworth_448x864_107f.mp4`, 448x864, 24 fps, 107 frames;
- source SHA256: `821c5b4dd7165bf55333545a24d3391d2394cacd5615aebea14cde183b2f5a3b`;
- DemoDay audio: `demoday15_first4s_32k_mono.wav`;
- DemoDay SHA256: `3803118cde9c77ef16277729e3b98b05eb55144cc8d641fbd05bd6c43de473a0`;
- Tom Cruise audio: `tom_cruise_first4s_32k_mono.wav`;
- Tom Cruise SHA256: `2c1f1ac9a31f4d723b50bf97741543466a5830bbb1ff979f935ea7f6d2f50580`;
- official Ref2VA checkpoint;
- FP16 video VAE, FP32 audio VAE, dense/default attention;
- 25 steps, `res_multistep`, `simple`, denoise 1.0, seed `424242`;
- LipForcing mask and exact audio lock;
- coupling unchanged: audio `.05`, reference `.15`, normalized residuals,
  blocks `25..49`, energy gate on, reference subtraction `0..100`;
- no LoRA, acceleration adapter, backend swap, mask change, or score bias.

## Modal proof

Both runs completed on the existing validated path:

- Volume: `hf-hub-cache-ref2va-lipsync`;
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition;
- ComfyUI `0.39.0`;
- Python `3.12.10`;
- Torch `2.10.0+cu130`;
- CUDA allocator: `cudaMallocAsync`;
- target and same-seed neutral histories completed;
- target and neutral MP4s downloaded.

Run roots:

- DemoDay15: `runs/ref2va_v4_prompt_baseline_hemsworth_20261213_demoday15/`;
- Tom Cruise: `runs/ref2va_v4_prompt_baseline_hemsworth_20261213_tom_cruise/`.

Prompt files:

- `runs/ref2va_v4_prompt_baseline_hemsworth_20261213/prompts/demoday15.txt`;
- `runs/ref2va_v4_prompt_baseline_hemsworth_20261213/prompts/tom_cruise.txt`.

The target prompt ids were `67942c0f-f9be-42bb-912c-27fe468e2f91` for DemoDay15
and `b6971c32-2388-49ab-a03d-4b0d91c506c0` for Tom Cruise. The corresponding
neutral ids were `b46983f1-5401-4b4c-bfe7-b59eda01f423` and
`9bbef498-6d69-40b6-aafc-3a820d474668`.

## Transcript verification failure

After rendering, the exact WAVs were sent to Gemini using the configured local
`GOOGLE_API_KEY` only to verify the prompt timing. Gemini returned:

DemoDay15:

```text
[0.00, 3.80] My name is Ronbo and I'm the co-founder of Magic Hour.
```

Tom Cruise:

```text
[0.00, 1.76] You keep your eyes only on me, understand?
[2.15, 3.73] Don't look down. Don't look around me.
```

The rendered DemoDay prompt used speech through `3.44` seconds. The rendered
Tom prompt used `0.52–2.45` and `2.45–3.42` speech windows. Those are not the
verified WAV intervals. Therefore this run cannot establish that correctly
timestamped transcript conditioning helps or fails. It is a manual V4-style
prompt-conditioning probe only.

## Visual comparison

The labeled side-by-side media put the archived accepted baseline on the left
and the new V4-style prompt output on the right:

- DemoDay15:
  `runs/ref2va_v4_prompt_baseline_hemsworth_20261213_demoday15/baseline_vs_baseline_enhanced.mp4`;
- Tom Cruise:
  `runs/ref2va_v4_prompt_baseline_hemsworth_20261213_tom_cruise/baseline_vs_baseline_enhanced.mp4`.

### DemoDay15

The new target shows somewhat larger mouth openings at several sampled points,
especially around approximately `0.5`, `1.5`, and `3.5` seconds. That is not a
clean win: the new neutral control also produces similar broad mouth/jaw
motion. The increased aperture is therefore not demonstrably tied to the
verified audio events. The baseline remains at least as natural and more
controlled; the new output does not show a reliable phoneme-shaped improvement.

### Tom Cruise

The new target is visually almost indistinguishable from the accepted
baseline. There is no clear new onset at the actual `0.00` speech start, no
clean separation around the actual `1.76–2.15` pause, and no reliable change at
the second utterance. The neutral control is similarly close to the target.
This is a negative result for useful prompt-driven lipsync improvement.

### Preservation

Both new videos preserve identity, portrait framing, eyes, pose, background,
lighting, beard, and clothing. No new texture break is obvious in the sampled
side-by-side frames. That preservation is good, but it does not compensate for
the absence of improved audio-conditioned timing.

## Verdict

The V4-style enhanced output is **rejected**. It did not produce a demonstrated
lipsync improvement. DemoDay15 has more generic mouth motion, and Tom Cruise
has no meaningful improvement. The extra aperture is not supported by cleaner
target-versus-neutral event timing and is therefore a regression risk, not a
quality gain. The accepted dense baseline remains the production reference.

Because the supplied prompt timings were wrong relative to the exact WAV, this
does not settle the separate question of a correctly verified transcript. It
does settle this artifact: the manually timed V4 prompt must not be promoted,
used as the new baseline, or repeated.

The only technically clean continuation would be one corrected prompt built
from the verified intervals above, with the same fixed graph and a same-seed
neutral control. That must be treated as one final transcript test, not a
prompt-format, timestamp, wording, or strength sweep. If that corrected test
does not improve event-localized mouth motion while keeping the neutral source
like, the current-weight Ref2VA branch should be closed.

## SYSTMS-Pose scan

The requested repository was cloned at:

`research/ComfyUI-SYSTMS-Pose`

Remote: `https://github.com/systms-ai/ComfyUI-SYSTMS-Pose.git`  
Revision: `1477718` (`0.2.0`)

It contains a CPU Wav2Vec2/acoustic-formant voice-to-13-viseme and jaw/tongue
pose generator, which could be useful as a separate external timing/pose
preprocessor. Its MiniMax H3 example is a portrait/image-to-video ControlNet
workflow using a Ref2V Turbo LoRA and Fun ControlNet-Union. It does not operate
on the accepted moving-video Ref2VA packed rows, LipForcing editable mask, or
native joint audio/video softmax. It has no native
`MiniMaxH3AudioReferenceCoupling` integration.

Decision: do not run or integrate SYSTMS-Pose into the current workflow. It is a
separate pose-ControlNet pipeline, not a principled current Ref2VA improvement.
