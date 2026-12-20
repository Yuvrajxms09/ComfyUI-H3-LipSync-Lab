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
6. The live schema exposes every node in `examples/prod_1.json` and the Pika
   LoRA filename.
7. A smoke prompt completes in `/history/{prompt_id}`.
8. `ffprobe` confirms the requested resolution, native 24 FPS, frame count,
   duration, and delivered soundtrack.

The production runner records the runtime contract in `run_manifest.json` and
labels the MLP mode as native `tensor_split(2)`. The workflow owns model
conditioning; `scripts/prod_script.py` owns staging, completed-history
retrieval, final audio muxing, frame validation, and run evidence.

## Long-output behavior

The packed-sequence MLP path bounds the largest intermediate MLP buffer by
processing large sequences in two halves. This is the runtime used for the
completed 1920x1088 / 10-second Pika smoke output and is the required path for
longer or higher-resolution generation tests.
