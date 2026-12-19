# Ref2VA V5 MLP-chunk isolation result

Date: 2026-12-19

## Finding

The isolated V5 runtime produced the operator-approved RDJ + Discord result
only after disabling the H3 DiT MLP chunking branch. The operator judged that
output good and equivalent to the separately reconstructed V2 result. This is
the first controlled reproduction that isolates a concrete runtime difference
between the current V5 code path and the saved V2 behavior.

The working interpretation is therefore:

> For this Ref2VA lipsync case, the V5 MLP-chunked execution path is the
> regression boundary. Running the same current V5 model path with the full
> packed-sequence MLP restored recovers the good behavior.

This is a case-level causal finding supported by the matched render and the
operator's visual review. It is not a claim that every H3 clip will respond
identically without a matched test.

## Controlled render

The changed variable was the H3 MLP implementation only. The worker used the
current V5 model source, but image-build patching removed the two-half
`tensor_split(2)` branch and restored one full `self.mlp(h)` call. The local
production source was not edited, and the production V5 app was not
redeployed.

Fixed contract:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors` checkpoint;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- Score Bias `2.0`, time scale `8.0`;
- 25 steps, `res_multistep`, `simple`, denoise `1.0`, seed `424242`;
- fixed LipForcing mask, zero mask growth, coupling `.05/.15`, blocks `25..49`,
  energy gate enabled, reference subtraction `0..100`;
- raw uploaded audio into the H3 audio path;
- no MelBand node, no AlignRestore/postprocess node, and no post-inference
  audio mux;
- 1248x704, 107 frames, native 24 FPS.

Evidence:

- isolated worker app: `modal-comfyui-h3-ref2va-v5-no-mlp-chunk-20261219`
- prompt: `61846f45-00bf-45de-8d0b-31e090c01de9`
- completed history: `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/history.json`
- output: `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/output/persistent_score_bias_01.mp4`
- V2 comparison output: `runs/ref2va_rdj_discord_1248x704_score_bias2_v2_reconstructed_20261219/output/persistent_score_bias_01.mp4`
- exact graph: `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/submitted_graph.json`
- run manifest: `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/run_manifest.json`

The history entry reports `status_str: success`, `completed: true`, and a
completed output node. The input source and WAV are the same contract used by
the V2 comparison run.

## Why this is technically plausible

The official ComfyUI H3 MLP optimization introduced a memory-saving branch for
large packed sequences: above the token threshold it evaluates the MLP in two
halves and copies the results into the existing buffer. The packed sequence
layout is not intentionally changed, but BF16 split-GEMM execution can select
different kernels and rounding paths from one full GEMM. That can change small
residuals repeatedly across the denoising stack. The present result shows that
those numerical differences are large enough to change the observed lipsync
behavior for this source/audio pair.

Reference: [ComfyUI H3 MLP chunking PR #18298](https://github.com/Comfy-Org/ComfyUI/pull/18298).

## Executed isolation matrix: Pika six-step on the no-chunk runtime

The experiment was separate from both V5 production and V2:

1. start from the good no-chunk V5 graph;
2. add `pika_h3_flex_ref2va_comfy_bf16.safetensors` at strength `1.0`;
3. use the validated Pika six-NFE bundle: `lcm` with manual sigmas
   `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0`;
4. hold the raw-audio, no-MelBand, no-postprocess, no-mux contract fixed;
5. run RDJ + Discord at 1248x704, then Hemsworth + Discord and Hemsworth +
   Rap God at the source's 448x864 resolution.

The 25-step Hemsworth no-chunk controls were rendered separately with the same
source/audio contracts. Each result has its own run root and completed-history
evidence. No production workflow, V5 source, V2 branch, or Modal volume was
modified by the experiment.

### Completed outputs

All five histories report `status_str: success` and `completed: true`. All
outputs are 107 frames at native 24 FPS with a 4.458333-second video stream
and the 4.45-second supplied audio stream.

| Case | 25-step no-chunk control | Six-step Pika + no-chunk |
|---|---|---|
| RDJ + Discord, 1248x704 | Existing control: `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/output/persistent_score_bias_01.mp4` | `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219_retry1/output/pika_flex6_no_mlp_chunk_01.mp4` |
| Hemsworth + Discord, 448x864 | `runs/ref2va_hemsworth_448x864_discord_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/output/persistent_score_bias_01.mp4` | `runs/ref2va_hemsworth_448x864_discord_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/output/pika_flex6_no_mlp_chunk_01.mp4` |
| Hemsworth + Rap God, 448x864 | `runs/ref2va_hemsworth_448x864_rapgod_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/output/persistent_score_bias_01.mp4` | `runs/ref2va_hemsworth_448x864_rapgod_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/output/pika_flex6_no_mlp_chunk_01.mp4` |

Pika prompt IDs:

- RDJ + Discord: `26851947-d8fb-4ce3-b771-942e9b1ee76b`
- Hemsworth + Discord: `0fde11be-e7aa-4fbe-a6f4-79f5ae1ffe41`
- Hemsworth + Rap God: `e0b466fe-824a-4c4e-9a20-f331c647d3ab`

The first RDJ Pika submission was intentionally not counted as a render: it
failed before denoising because the copied 25-step trace metadata still
contained index `12`, which is invalid for six intervals. Its error record is
preserved at `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/history.json`.
The retry changed only that output-neutral trace index list to `0,2,5`; the
sampling arm remained six-step Pika throughout.

### Additional completed pair: RDJ + Rap God

The same two-arm comparison was completed at 1248x704 using the matched RDJ
Rap God source and 4.45-second WAV. Both histories report success and both
outputs are 107 frames at native 24 FPS with a 4.458333-second video stream.

- 25-step no-chunk/no-LoRA control, prompt
  `8c322c16-10bf-495a-a328-1f3d52f235b3`: `runs/ref2va_rdj_1248x704_rapgod_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/output/persistent_score_bias_01.mp4`
- Six-step Pika/no-chunk arm, prompt
  `0c6a1785-4a54-4354-8a74-2f3af2dbe406`: `runs/ref2va_rdj_1248x704_rapgod_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/output/pika_flex6_no_mlp_chunk_01.mp4`

## Current next test

The next falsifiable test is operator visual review of each matched 25-step
control against its six-step Pika/no-chunk output, focusing on lipsync and
mouth/teeth texture. No further runtime change is authorized by this record
until that review is complete.
