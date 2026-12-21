# Ref2VA 1080-class memory benchmark — 2026-12-21

This record covers the isolated memory-parity branch, not the production
checkout. The production graph and quality contract were unchanged:

- official Ref2VA checkpoint and pinned H3 runtime;
- native six-step Pika H3 Flex lane with native H3 `tensor_split(2)` MLP;
- dense/default attention, Score Bias `2.0` / time scale `8.0`;
- fixed LipForcing mask, exact audio lock, MelBand conditioning;
- exactly one `LipForcingNotebookPostprocess` / AlignRestore node;
- original input audio muxed once by `prod_script.py`.

## What the isolated patch changed

The worker was built from Lab main `483611a` plus the isolated branch ending at
`7a28c6c`, with the H3 runtime from
`de86439a7ae440f1b3c66da92987423c31cddee5` plus the isolated runtime commit
`b9639a2c`.

`H3_MEMORY_OPTIMIZED=1` enabled two runtime-preserving changes:

1. H3 Q/K/V views were kept non-contiguous where the pinned native runtime can
   consume them, avoiding three full-sequence `.contiguous()` copies.
2. Score Bias was evaluated in query tiles. The bias values and packed-row
   ordering were unchanged, but each tile still allocated a dense additive mask
   of shape `[1, 1, query_tile, all_keys]`.

The native MLP split remained active. It was not removed, replaced, or moved to
the runner.

## Actual 1080-class runs

Both runs used the same 1920x1088 source staging and the real
`man_speak.mp3` audio supplied by the operator. Both apps passed health and
schema preflight, reported ComfyUI 0.48.0 / Torch 2.10.0+cu130 / RTX PRO 6000,
and logged the memory flags before the prompt was submitted.

### 20 seconds

- app: `ref2va-memory-parity-1080-20s-r2-20261221`
- prompt: `48b446f3-3855-433e-b044-5399045bf722`
- run directory: `runs/ref2va_memory_parity_1080_20s_20261221_retry2`
- environment: `H3_SCORE_BIAS_QUERY_CHUNK=4096`,
  `H3_ATTENTION_QUERY_CHUNK=4096`
- completed history: yes, with error
- failure node: `125 / SamplerCustomAdvanced`
- direct allocation: `Requested 3.49 GiB`; current PyTorch allocation
  `38.80 GiB`; CUDA free `22.91 GiB`
- stack: `score_bias.py:132 torch.zeros`, called by the H3 attention wrapper
- no denoising step completed; no VAE decode, AlignRestore, CreateVideo, or
  audio mux occurred

### 25 seconds

- app: `ref2va-memory-parity-1080-25s-r2-20261221`
- prompt: `2332494b-b5e7-4ad3-b295-20df5ba00f3f`
- run directory: `runs/ref2va_memory_parity_1080_25s_20261221_retry2`
- environment: `H3_SCORE_BIAS_QUERY_CHUNK=4096`,
  `H3_ATTENTION_QUERY_CHUNK=4096`
- completed history: yes, with error
- failure node: `125 / SamplerCustomAdvanced`
- direct allocation: `Requested 4.34 GiB`; current PyTorch allocation
  `48.21 GiB`; CUDA free `16.58 GiB`
- stack: `score_bias.py:132 torch.zeros`, called by the H3 attention wrapper
- no denoising step completed; no VAE decode, AlignRestore, CreateVideo, or
  audio mux occurred

## What improved

The direct Score Bias temporary request was reduced from the historical full
matrix request of about `18.36 GiB` on the old 20-second run to `3.49 GiB` on
the tiled 20-second run. The 25-second run also entered through the tiled path
and requested `4.34 GiB`, instead of reaching the old H3 K/V contiguous failure
first.

The full-sequence Q/K/V `.contiguous()` copies were removed from the isolated
H3 attention seam. This change was active in the worker, but the run failed
before the execution reached a completed denoising step, so it has not yet
been credited with an end-to-end memory win.

## What did not improve

The worker still materialized a large additive mask for every Score Bias tile.
The allocation was smaller, but it remained proportional to
`query_tile * all_keys`. At 25 seconds, the increased packed sequence also
left less headroom, so the smaller tile did not make the job fit.

Both optimized runs failed at Score Bias before the H3 K/V attention path could
be exercised. Therefore the current result does not disprove the prior 25-second
K/V contiguous OOM; it shows that Score Bias is now the earlier gate. The MLP
was not the active failure site in either run.

Async weight offloading was present in the ComfyUI logs, but it cannot rescue a
single device allocation that still exceeds the remaining CUDA headroom. It is
useful for the resident-weight/activation tradeoff and for later stages, not a
replacement for removing this materialized Score Bias matrix.

SageAttention was not a direct fix for this error. The ComfyUI Sage dispatcher
falls back to PyTorch when a mask is present unless the installed Sage build
explicitly supports masks. Even a masked Sage kernel would receive the already
materialized mask from the caller. Sage is therefore a possible speed/memory
optimization for the unmasked base attention, but not the current Score Bias
allocation unless the Score Bias representation is changed first.

## Next falsifiable implementation hypothesis

H3 video rows share the same first (time) coordinate for all spatial tokens in
one temporal slice. The Score Bias formula depends on that time coordinate and
the key time, not on spatial position. Therefore all query rows in one temporal
slice have the same key-bias vector. We can preserve the exact formula while
passing a broadcast mask of shape `[1, 1, 1, all_keys]` for each temporal slice
instead of `[1, 1, query_tile, all_keys]`.

This was implemented in commit `856dfb6` and deployed as the next isolated
test. It changes only the Score Bias mask representation; it does not change
the bias strength, audio rows, mask geometry, Pika schedule, MLP split,
sampler, seed, or postprocess contract.

The implementation must log the number and size of temporal groups. A successful
20/25-second history and downloaded MP4 are required before treating the change
as a real result. A completed render must still pass the existing AlignRestore,
audio-lock, ffprobe, and visual-quality checks.

## Time-group test evidence

The dedicated time-group apps used the operator's 1920x1088 source and
`man_speak.mp3`, with the same 20.0s/25.0s duration pair and the same
production graph. The 20s prompt was
`697628fe-4ee8-4746-a01f-4e01ae135934`; the 25s prompt was
`b014860d-9fbe-4f6e-aded-7c57d0924106`.

The 20s worker reached the new Score Bias implementation and logged
`rows=21536`, `keys=1924`, `temporal_groups=142`, `max_group_rows=220`,
`query_chunk=4096`, and `mask_rows=1`. It completed all six denoising
intervals without the former Score Bias OOM. Completed history, download,
ffprobe, notebook-parity postprocess, and original-audio muxing were verified
under `runs/ref2va_memory_timegroups_1080_20s_20261221/`.

The accepted final artifact is
`runs/ref2va_memory_timegroups_1080_20s_20261221/output/`
`pika_flex6_tensor_split_mlp_01.mp4`: 1920x1088, 24 FPS, H.264/AAC, exactly
20.000 seconds. Its run manifest records `postprocess=true`,
`postprocess_node=LipForcingNotebookPostprocess`, and `audio_mux=true`.
The completed worker app was stopped after artifact verification.

The 25s worker also reached the new Score Bias implementation and logged
`rows=27112`, `keys=2320`, `temporal_groups=177`, `max_group_rows=220`,
`query_chunk=4096`, and `mask_rows=1`. It did not throw the former Score Bias
OOM. It then aborted with
`c10::AcceleratorError: CUDA error: invalid argument` from
`CUDAMallocAsyncAllocator::free_impl`, with the Python stack entering the
reference-only attention call. Modal restarted the web server, so there is no
completed `/history` entry or MP4 for this prompt. This is an allocator/runtime
regression or pressure failure, not evidence of a successful render and not a
Score Bias OOM.

The follow-up branch commit `cb4f2f1` materializes only the bounded reference
K/V slices before passing them to ComfyUI's single-owner attention wrapper.
This is isolated and has passed static checks; it has not yet been rendered.

Additional source inspection found the same allocator signature in an open
ComfyUI report for a patched H3-like model: `c10::AcceleratorError: CUDA error:
invalid argument` from `CUDAMallocAsyncAllocator::free_impl` under
ComfyUI's AIMDO malloc graph, with `--disable-comfy-compiler` eliminating the
abort. The Star7 H3 implementation independently scopes that workaround to its
patched H3 forward rather than changing model math. The isolated branch now
contains the same scoped, output-neutral guard in commit `f9b2a84`; it is the
next runtime variable to test alongside the bounded reference K/V slices.

## Compiler-workaround pair in flight

The next isolated pair combines the bounded temporal-group Score Bias path,
the bounded reference K/V slices, and the scoped AIMDO workaround. It does not
enable SageAttention, FlexAttention, sparse attention, or any model/weight
change. The same production graph, native `tensor_split(2)`, Pika six-step
schedule, mask, audio lock, coupling values, and AlignRestore contract remain
fixed.

The 20s prompt `d60fd947-204b-4584-8cb1-a7e8923ab087` completed all six
intervals without an OOM or invalid-argument allocator error. Its completed
history, downloaded output, ffprobe result, notebook-parity postprocess, and
original-audio mux were verified under
`runs/ref2va_memory_compiler_1080_20s_20261221/`. The final artifact is
1920x1088, 24 FPS, H.264/AAC, and exactly 20.000 seconds. Its manifest records
`postprocess=true`, `postprocess_node=LipForcingNotebookPostprocess`, and
`audio_mux=true`.

Its ComfyUI execution time was `01:42:49`. The six sampler intervals advanced
at approximately 16:00 each (about 1:36 of sampler work); the remainder was
VAE decode, LipForcing/AlignRestore, output creation, and original-audio mux.

The 25s prompt
`1c003ab5-5326-4d90-a44e-7e6a688e1d57` reached `6/6` at `2:28:51` of sampler
time without an OOM or allocator error. It then completed history, downloaded
the final MP4, ran notebook-parity AlignRestore and original-audio muxing, and
passed ffprobe. ComfyUI reported `Prompt executed in 02:37:09`; the final
artifact is 1920x1088, 24 FPS, H.264/AAC, and exactly 25.000 seconds under
`runs/ref2va_memory_compiler_1080_25s_20261221/`. Its manifest records
`postprocess=true`, `postprocess_node=LipForcingNotebookPostprocess`, and
`audio_mux=true`. Its repeated interval cadence was approximately 24:49 per
interval. The exact-PID watcher stops the app 60 seconds after the runner
exits.

## 30s timing evidence

The 30s prompt `7a7b24ae-1309-4e0a-997d-78412cf5f2f5` uses the same isolated
compiler-workaround image and the same 1920x1088 production graph. It reached
`1/6` at `37:07`, with the progress estimate
`<3:05:36, 2227.38s/it`; its Score Bias dimensions were
`rows=33570`, `keys=2774`, `temporal_groups=217`, and `max_group_rows=220`.
This gives an approximate sampler total of `3:42:43` if the first-interval
cadence holds, before VAE/postprocess/mux finalization. The deployed worker
still has the original three-hour Modal timeout (`10800` seconds), so it is
likely to need a clean replacement deployment with a five-hour timeout if it
does not finish within the current worker lifetime. No duplicate replacement
was started while this job remained active.

The app name contains `compiler` because the test scopes
`disable_comfy_compiler=True` around the patched H3 forward to bypass AIMDO
malloc-graph replay. This is a ComfyUI runtime allocator/replay workaround,
not a TorchInductor model compilation and not a change to the H3 attention
math.

## Research references inspected

- ComfyUI issue [#15781](https://github.com/Comfy-Org/ComfyUI/issues/15781):
  SageAttention did not change the H3 OOM caused by the sampling working set;
  the issue separates resident-weight budgeting from activation memory.
- PyTorch [FlexAttention](https://pytorch.org/blog/flexattention/):
  `score_mod` can apply a position-dependent bias inside a fused kernel without
  materializing an SxS bias. This is a credible later implementation, but it
  needs a Torch 2.10/Blackwell canary and numerical parity check before entering
  production.
- ComfyUI open PR [#18411](https://github.com/Comfy-Org/ComfyUI/pull/18411):
  boolean-mask support in other attention paths does not solve this floating
  additive Score Bias allocation.
- `jiangzechunwnl-source/ComfyUI-H3-LowVRAM`: full-K/V attention with 1024-row
  Q/MLP chunking; relevant to generic activation memory, but its unmasked
  attention path does not remove this Score Bias matrix.
- `anitman/H3MotionRefSteer`: a high-signal H3 implementation that uses one
  broadcast `[1,1,1,S]` key-bias vector per time group and 4096-row query
  chunks. Its bias is likewise constant across spatial rows in a time slice;
  this directly supports the next hypothesis, while its steering semantics are
  not being imported into the production graph.

