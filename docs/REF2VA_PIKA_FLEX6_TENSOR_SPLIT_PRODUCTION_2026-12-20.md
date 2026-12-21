# Ref2VA Pika Flex six-step production lane

Date: 2026-12-20

## Production contract

```text
ComfyUI-H3-Ref2VA fork, pinned ComfyUI 0.48.0 runtime
native H3 tensor_split(2) MLP path for packed sequences above 8192 tokens
official Ref2VA checkpoint
FP16 video VAE + FP32 audio VAE
dense/default attention
Pika H3 Flex Ref2VA LoRA, strength 1.0
LCM sampler, six intervals, validated manual sigma schedule
Score Bias 2.0, time scale 8.0
audio/reference coupling .05/.15, blocks 25..49
normalized residuals, energy gate enabled, reference steps 0..100
fixed LipForcing mask, zero mask growth, exact supplied audio lock
MelBand conditioning for the audio-latent path
notebook-parity LipForcingNotebookPostprocess + AlignRestore after VAE decode
native 24 FPS, seed 424242
```

The dense 25-step/no-LoRA graph remains the regression control. The Pika
six-step lane is the speed/quality production path.

## Runtime verification

The runtime installer and Modal image must verify all of the following before
accepting traffic:

1. ComfyUI `0.48.0` is installed from the pinned H3 fork.
2. The H3 model source contains the row-mask metadata seam.
3. The active H3 model source contains `MLP_CHUNK_TOKENS = 8192` and
   `h.tensor_split(2)`.
4. The full-sequence fallback `self.mlp(h)` remains present for shorter
   sequences.
5. Score Bias is active through the committed Lab hook.
6. The live schema exposes every node in `examples/prod_1.json`, including
   `LipForcingNotebookPostprocess`, and the Pika LoRA filename.
7. A smoke prompt completes in `/history/{prompt_id}`.
8. `ffprobe` confirms the requested resolution, native 24 FPS, frame count,
   duration, and delivered soundtrack.

The production runner records the runtime contract in `run_manifest.json` and
labels the MLP mode as native `tensor_split(2)`. The workflow owns model
conditioning and the notebook-parity mouth composite/AlignRestore stage;
`scripts/prod_script.py` owns staging, graph wiring validation,
completed-history retrieval, final audio muxing, frame validation, and run
evidence.

The verified Modal reproduction uses:

```text
GPU: RTX-PRO-6000
Volume: hf-hub-cache-ref2va-lipsync
ComfyUI: Yuvrajxms09/ComfyUI-H3-Ref2VA@de86439a7ae440f1b3c66da92987423c31cddee5
ExactAudioLock: Yuvrajxms09/ComfyUI-H3-ExactAudioLock-H3@302180ef99ed228fc9364750ab28661479460acb
LipSync Lab code in the Modal image: Yuvrajxms09/ComfyUI-H3-LipSync-Lab@82a927ec2deda397a9f6a3949a3fb2388bb319ce
LipSync Lab current main documentation: ee9e5cf9259d4ad1d0fe953561847cc0c1a71b15
LipForcing: cvlab-kaist/LipForcing@fc864771eb347ca3ccaaef9c0b583ff6ccc9f184
Torch: 2.10.0+cu130
```

The operator-reviewed matched outputs show no observed lipsync-quality
regression versus the earlier explicit no-MLP patch. This is tested visual
equivalence, not bitwise or phoneme-level proof. The no-MLP patch is not the
production runtime: it OOM'd on a tested `1920x1088`, `10.0s` attempt, while
native `tensor_split(2)` completed the same 1080-class lane at `10.0s` and
`15.0s`.

## Long-output behavior

The packed-sequence MLP path bounds the largest intermediate MLP buffer by
processing large sequences in two halves. This is the runtime used for the
completed 1920x1088 / 10-second Pika smoke output and is the required path for
longer or higher-resolution generation tests.

## Duration evidence

These are tested results, not hard theoretical limits:

- `1920x1088`: `10.0s` and `15.0s` completed with native tensor splitting.
  `15.0s` is the longest successful 1080-class run tested so far, not a hard
  maximum. Separate `20.0s`, `25.0s`, and `30.0s` attempts on the native
  `tensor_split(2)` production path failed with CUDA OOM. These are
  source- and memory-state-dependent test results, not a universal duration
  ceiling.
- `1248x704`: `20.0s` completed and is the longest 720-class result tested so
  far, not a proven maximum. A longer 30s attempt also OOM'd in one tested
  configuration.

The verified 1080-class tensor-split runs are:

- `runs/ref2va_remote_lab_repro_letthem1080_10s_de864_20261220/`
- `runs/ref2va_remote_lab_repro_letthem1080_15s_de864_20261220/`

Their manifests record six steps, the Pika LoRA, native `tensor_split(2)`,
completed history, and downloaded MP4s. The failed 1080-class 20s evidence is
under `runs/ref2va_remote_lab_repro_letthem1080_20s_de864_20261220/`; its
history records an `18.36 GiB` allocation request with `17.12 GiB` free. The
separate 25-second test and its prompt ID are documented in
`docs/REF2VA_DURATION_LIMITS_2026-12-21.md`.

Treat `15s at 1080p` and `20s at 720p` as longest successful tests, not hard
limits.
