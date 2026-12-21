# Current Ref2VA production state — 2026-12-21

This is the authoritative starting point for a fresh H3 lipsync chat. Read it
before proposing a render, changing code, or discussing duration limits. It
supersedes older no-postprocess and no-MLP wording where they conflict with
the current lane.

## Current production contract

Use only these Lab artifacts together:

- `examples/prod_1.json`
- `scripts/prod_script.py`
- `modal_deployment.py`

The lane is:

- official Ref2VA checkpoint
- ComfyUI `0.48.0` from
  `Yuvrajxms09/ComfyUI-H3-Ref2VA@de86439a7ae440f1b3c66da92987423c31cddee5`
- native H3 packed-sequence MLP optimization, `tensor_split(2)`
- RTX PRO 6000, FP16 video VAE, FP32 audio VAE, dense/default attention
- Pika H3 Flex Ref2VA LoRA, six LCM intervals, seed `424242`
- fixed LipForcing mask, zero mask growth, exact audio lock
- MelBand conditioning, audio/reference coupling `.05/.15`, blocks `25..49`,
  energy gate enabled
- Score Bias `2.0`, time scale `8.0`
- native 24 FPS
- notebook-parity `LipForcingNotebookPostprocess` / AlignRestore

The baseline with Score Bias disabled is not a fallback for this contract. It
is a diagnostic control only. The hard quality decision and matched RDJ +
Discord evidence are recorded in
[`REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md`](REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md).

If the Score Bias lane reaches an OOM, keep Score Bias enabled and investigate
the memory use at that path. Do not disable Score Bias to make a render fit:
the operator-reviewed baseline output had bad/insufficient visible mouth
motion, while the matched Score Bias output had perfect, accepted lipsync.

## AlignRestore is mandatory

The postprocessing node is part of the production workflow, not an optional
display step or a manual afterthought. In `prod_1.json`:

1. `VAEDecode` sends decoded frames to exactly one
   `LipForcingNotebookPostprocess` node.
2. That node receives the source video and the fixed LipForcing mask using the
   pinned `LipForcing` installation.
3. Its output is sent to `CreateVideo`.
4. The runner validates that the node exists and that this wiring is present;
   a graph without it must fail preflight rather than silently render a
   different production lane.

`prod_script.py` owns staging, duration-field wiring, live schema checks,
completed-history retrieval, final frame validation, and one final mux of the
original input audio. The workflow owns MelBand conditioning and the decoded
mouth composite/AlignRestore stage. MelBand audio is never used as the final
delivered soundtrack.

## Verified duration evidence

At `1920x1088`, the longest successful test is **15 seconds**. Separate
production-lane tests at **20 seconds** and **25 seconds** both failed with
CUDA out of memory during sampling, before VAE decode or AlignRestore. A
separate 30-second 1080-class attempt also OOM'd. These are confirmed results
for the tested source, runtime, and memory state—not a proof that 20, 25, or
30 seconds is universally impossible.

At `1248x704`, 20 seconds has completed successfully and is the longest 720-
class duration tested so far, not a hard maximum.

Full prompt IDs and allocation evidence are in
[`REF2VA_DURATION_LIMITS_2026-12-21.md`](REF2VA_DURATION_LIMITS_2026-12-21.md).

## Current engineering objective

The next objective is to unlock longer **1080-class** renders, with a target
range of roughly 25–35 seconds. Duration work must preserve the complete
production contract above, especially Pika six-step sampling, native
`tensor_split(2)`, Score Bias, MelBand conditioning, exact audio lock, fixed
mask, and AlignRestore. Do not remove AlignRestore to make a duration test
fit; it improves the delivered output and is required for production parity.
Do not switch to the baseline lane to make a duration test fit either; duration
and VRAM work must optimize the selected Score Bias path.

For each duration experiment, change only the duration unless a separately
named memory/runtime hypothesis is being tested. Record the completed history
or exact OOM, GPU allocation evidence, and whether decode, AlignRestore, mux,
and final media validation were reached. A failure at one duration is not a
universal ceiling.
