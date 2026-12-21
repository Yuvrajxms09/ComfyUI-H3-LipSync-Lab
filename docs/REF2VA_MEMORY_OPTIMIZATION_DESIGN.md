# Ref2VA memory optimization design

This branch contains output-preserving memory changes for the 1080-class
Ref2VA lane. It does not change the checkpoint, LoRA, packed-row layout,
rotary positions, audio lock, LipForcing mask, Score Bias values, coupling,
sampler, AlignRestore, or muxing contract.

## Changes

### Score Bias query tiling

The previous implementation allocated one additive tensor with shape
`[1, 1, editable_video_rows, all_packed_keys]`. The non-zero values only cover
the selected condition/target audio keys, but the dense mask still covered all
keys. `score_bias.py` now evaluates editable query rows in tiles. Each tile
uses the same `abs(video_time - audio_time)` formula, the same `BIAS=2.0`, and
the same `TIME_SCALE=8.0`; only the temporary mask's query axis is bounded.

The optimized path is opt-in so the pinned production behavior remains
unchanged until parity is accepted. Enable it with:

```text
H3_MEMORY_OPTIMIZED=1
```

The default query tile is 4096 rows. It can be made explicit with
`H3_SCORE_BIAS_QUERY_CHUNK=<positive integer>`.

The optimized path now groups contiguous video rows by their H3 temporal
position. Spatial rows in one temporal slice have the same
`abs(video_time - audio_time)` bias, so the attention call receives one
broadcast `[1, 1, 1, all_packed_keys]` vector for that group. This preserves
the per-row score exactly while removing the query-axis multiplication from
the temporary mask. Very large or irregular groups are still split by the
same query-tile limit.

### Native H3 Q/K/V layout

The Lab attention override previously called `.contiguous()` on all three
transposed Q/K/V views, creating full-sequence copies before attention. The
optimized path retains the native H3 view layout. Set
`H3_LAB_CONTIGUOUS_QKV=1` only for a compatibility comparison with the old
materializing path.

`H3_ATTENTION_QUERY_CHUNK=<positive integer>` optionally evaluates the dense
attention output in query tiles. With `H3_MEMORY_OPTIMIZED=1` and no explicit
value, it defaults to 4096. The operation remains dense and uses the same
backend, rows, mask, and values for every query; this is not windowed or sparse
attention.

### MLP preservation

The pinned H3 runtime's native DiT MLP `tensor_split(2)` path is retained. The
same bounded SwiGLU evaluation is also applied to `RefinerBlock`, whose MLP
previously remained full-sequence. The split is rowwise and does not change
weights, activation order within a row, or packed-row ordering.

The Lab branch remains compatible with the pinned production runtime for the
attention changes. The Refiner change becomes active only when the separate
H3 runtime branch is published and the Modal image is explicitly repinned to
that runtime commit; the current production pin is not silently changed.

## Explicitly excluded

This branch does not add SageAttention as a replacement, sparse/windowed
attention, token pruning, a new checkpoint/LoRA, multi-GPU execution, CPU VAE,
or a change to the production postprocess. Those options alter either the
current failing allocation's location without removing it or the accepted
conditioning/output semantics.

## Required validation before use

No render is implied by this branch. Before enabling it on a worker, compare
the fixed lane against this branch at the same source, audio, resolution,
duration, seed, and graph. Require completed history, downloaded MP4, ffprobe,
and the existing mouth/teeth, target-vs-neutral, upper-face, background,
AlignRestore, and audio-lock checks. First inspect memory telemetry at the
Score Bias mask, Q/K/V layout, attention backend, DiT MLP, and Refiner MLP
boundaries.
