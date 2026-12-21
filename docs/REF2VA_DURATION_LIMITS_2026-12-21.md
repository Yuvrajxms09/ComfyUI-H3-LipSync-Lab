# Ref2VA duration evidence — 1080-class native tensor-split lane

This document records the latest controlled duration tests for the production
lane. These are empirical results for the tested source, GPU, runtime, and
memory state; they are not a theoretical H3 duration ceiling.

## Runtime and graph held fixed

- ComfyUI `0.48.0`, pinned H3 fork revision
  `de86439a7ae440f1b3c66da92987423c31cddee5`
- RTX PRO 6000
- Official Ref2VA checkpoint, FP16 video VAE, FP32 audio VAE
- Pika H3 Flex Ref2VA LoRA, six LCM intervals, seed `424242`
- Native 24 FPS, fixed LipForcing mask, exact audio lock
- MelBand conditioning, coupling `.05/.15`, energy gate, Score Bias `2.0`
  with time scale `8.0`
- Notebook-parity `LipForcingNotebookPostprocess` / AlignRestore

## Native `tensor_split(2)` behavior

The H3 model's `tensor_split(2)` branch was already present in the pinned
ComfyUI runtime and is the built-in packed-sequence MLP memory optimization for
long sequences above the configured token threshold. It is not a workflow JSON
setting and is not a patch injected by `prod_script.py`. The runner uses the
pinned ComfyUI fork that contains this native behavior; production must not
silently replace it with the historical explicit no-MLP path.

## Results

The same `1920x1088` source and production graph were used for both failed
duration tests. Each failed during the first sampling pass at
`SamplerCustomAdvanced`; neither reached VAE decode, AlignRestore, or final
audio muxing, and neither produced an MP4.

- **20 seconds:** prompt `496d6a21-0371-4572-bb6e-9b55cbd56ab2`, app
  `ref2va-pika-v6-alignrestore-1080-20s`. `torch.OutOfMemoryError` while the
  Score Bias attention buffer was being allocated: `35.51 GiB` allocated,
  `18.36 GiB` requested, and `17.12 GiB` reported free.
- **25 seconds:** prompt `6656f563-be71-4f81-b8b9-a26e2fa97f94`, app
  `ref2va-pika-v6-alignrestore-1080-25s`. `torch.OutOfMemoryError` in the H3
  attention K/V transpose/contiguous allocation: `43.74 GiB` allocated,
  `7.60 GiB` requested, and `20.24 GiB` reported free.

Both dedicated Modal apps were stopped after their completed error histories.
The detailed local artifacts remain under the corresponding `runs/` directories
in the operator workspace; the prompt IDs above make the tests unambiguous.

## Interpretation

`1920x1088` at 10 and 15 seconds has completed successfully with native
`tensor_split(2)`. The 20-second and 25-second attempts above both OOM'd, so
they are confirmed failures for these tested configurations. They do not prove
that every 20- or 25-second H3 render is impossible. Any future duration test
must preserve the production graph, native tensor-split runtime, source,
resolution, seed, and media contract, changing only the duration.
