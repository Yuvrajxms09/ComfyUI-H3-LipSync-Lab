# Ref2VA production quality lock: Score Bias 2 + AlignRestore — 2026-12-22

## Decision

The ordinary Ref2VA production lane is **Score Bias 2.0 with time scale 8.0,
MelBand conditioning, Pika H3 Flex at six LCM intervals, and notebook-parity
AlignRestore**.

The dense/native baseline with Score Bias disabled is a **diagnostic control
only**. It is not an alternative production lane and it must never be used as
an automatic or manual fallback when the Score Bias lane runs out of memory.
This is a hard quality gate, not a preference:

> If Score Bias cannot complete because of VRAM pressure, investigate and fix
> the memory use in the Score Bias production path. Do not disable Score Bias
> merely to obtain a completed but lower-quality output.

This rule remains in force even when a baseline render would fit in VRAM and a
Score Bias render would not. A successful baseline render does not satisfy a
production request when its lipsync quality fails the selected quality gate.

## Quality evidence

The decision is based on the operator's review of matched outputs, not on the
fact that one path may use less memory. The fresh RDJ + Discord comparison was
run with the same source video, Discord WAV, 1248x704 output, native 24 FPS,
seed, Pika H3 Flex six-step schedule, MelBand conditioning, coupling values,
fixed mask, exact audio lock, AlignRestore postprocess, and corrected final
audio mux. The intended behavior-changing comparison variable was Score Bias;
the temporal-group backend on the Score Bias arm was an internal memory
implementation change intended to preserve the same math and output contract:

- Baseline: `score_bias_enabled=false`, prompt
  `66dd4cc2-0327-46b2-a539-f5145760407e`, run
  `rdj_704_discord_baseline_muxfix2_20261222`.
- Score Bias: `score_bias_enabled=true`, bias `2.0`, time scale `8.0`, prompt
  `c6200674-c30e-410c-b3c8-e34dc76fd910`, run
  `rdj_704_discord_scorebias_20261222`.

The Score Bias run completed all six sampling intervals and produced a valid
1248x704, 24-FPS MP4 with the complete 4.45-second Discord soundtrack. Its
runtime trace proved the memory-safe temporal-group Score Bias path was active
(`rows=1078`, `keys=676`, `temporal_groups=32`, `max_group_rows=40`). The
operator's review found the Score Bias output to have perfect, accepted
lipsync for this case, while the matched baseline output had bad and
insufficient visible mouth motion. That result is sufficient to reject baseline as a
production substitute; it does not claim that every source and audio pair has
identical quality or that “perfect” is a universal objective metric.

The complete run and mux evidence is recorded in
[`REF2VA_MEMORY_OPTIMIZATION_BENCHMARK_2026-12-21.md`](REF2VA_MEMORY_OPTIMIZATION_BENCHMARK_2026-12-21.md), under **Fresh Discord baseline rerun after mux fix** and **Fresh RDJ + Discord Score Bias rerun**.

## Operational rules

1. Routine renders must use `examples/prod_1.json` and
   `scripts/prod_script.py` with Score Bias active. The worker must prove
   `H3_SCORE_BIAS_SERVICE=1`, `H3_SCORE_BIAS_ACTIVE=1`, and the fixed
   `2.0/8.0` settings in its manifest/logs.
2. `LipForcingNotebookPostprocess`/AlignRestore remains mandatory. It is part
   of the accepted output contract and cannot be removed to save memory.
3. Baseline runs are permitted only when the operator explicitly requests a
   labeled diagnostic or regression A/B. Their manifests must prove
   `score_bias_enabled=false`, and their outputs must be labeled
   **diagnostic — not production**.
4. A baseline result must never be silently substituted for a failed Score
   Bias job, used as the delivered output, or presented as equivalent quality
   because it completed successfully.
5. When Score Bias OOMs, preserve the exact failure evidence and investigate
   the Score Bias memory path—temporal grouping, query chunking, Q/K/V layout,
   allocator lifetime, and other isolated runtime changes—while keeping the
   quality contract fixed. Do not respond by disabling Score Bias.
6. This lock does not authorize Score Bias strength, time-scale, routing,
   coupling, mask, sampler, resolution, FPS, or LoRA sweeps. Any such change
   is a separately named quality experiment and cannot replace the selected
   production lane without operator review.

## Why memory success is not enough

The baseline and Score Bias paths do not have the same attention behavior.
Score Bias is part of the selected lipsync mechanism, so a baseline run can
avoid the Score Bias allocation while also removing the behavior that makes
the mouth track the audio acceptably on difficult cases. VRAM success is
therefore only an execution result; it is not a quality result. The production
decision is to optimize the implementation at the failing Score Bias path,
not to trade away the accepted lipsync behavior for a lower-memory baseline.
