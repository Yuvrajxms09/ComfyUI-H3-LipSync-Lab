# RDJ cleaned Despacito partial-run boundary — 2026-12-15

The operator identified the first clear problem in the RDJ high-resolution
cleaned-Despacito output at approximately `1.4 s`. This note records only the
future segment-run contract for that RDJ case. No Modal or Colab inference was
run while recording it.

## Exact cut to use later

The H3 source grid is 24 fps. Use old frame 34 as the boundary:

```text
discard old frames 0..33
retain old frames 34..106
cut time: 34 / 24 = 1.416667 s
retained frames: 73
retained H3 duration: 73 / 24 = 3.041667 s
```

This is the practical version of “remove the first 1.4 seconds.” It avoids an
ambiguous container seek and keeps the cut on an H3 frame boundary.

## Required future preparation

When this segment is explicitly authorized for inference:

1. Make a new source clip whose local frame 0 is old frame 34. Keep old frame
   order through frame 106 and normalize it to 24 fps.
2. Trim the exact fitted cleaned Despacito WAV at `1.416667 s` as well. Do not
   start the video at frame 34 while passing audio from time zero.
3. Fit the remaining audio to the new 73-frame H3 timeline. Preserve the
   waveform; only add trailing silence if the frame-grid duration is slightly
   longer. Do not stretch or loop it.
4. Regenerate `LipForcingMask` on the shortened source. Do not crop or reuse
   the full-clip mask, source latent, or full-clip time metadata.
5. Use the canonical normal `VHS_LoadVideo` graph with explicit 32-aligned
   output dimensions. Its target-canvas `IMAGE` must feed the Ref2VA
   reference-video, LipForcing, and source-preservation image branches.
6. Set H3 `length=73`. This is already valid because `73 % 17 == 5`.
7. Keep the approved baseline fixed: official Ref2VA, FP16 video VAE, FP32
   audio VAE, dense/default attention, 25 `res_multistep/simple` steps, seed
   `424242`, LipForcing, exact audio lock, coupling `.05/.15`, blocks `25..49`,
   energy gate enabled, and no score bias, LoRA, or adapter.
8. Review the segment against the matching source segment and the exact audio
   events. Treat it as a new local timeline; do not claim that its first frame
   is continuous with the discarded part without checking the boundary.

The shorter temporal contract reduces the target-video latent time positions
from 32 to 22 in the current H3 implementation, and also shortens the target
audio timeline. The actual Modal time/memory reduction is runtime-dependent;
do not promise a fixed percentage.

## Scope lock

This note does not classify or select bad intervals for RDJ Rap God or Chris
Evans Despacito. Those comparison videos are being left for operator review.
Only add a future cutoff for either case after the operator identifies the
section.
