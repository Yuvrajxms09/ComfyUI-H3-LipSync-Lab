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
cadence holds, before VAE/postprocess/mux finalization. The original worker
for this prompt had the three-hour Modal timeout (`10800` seconds), so it was
superseded by a fresh six-hour deployment before the 30s attempt was allowed
to continue.

The app name contains `compiler` because the test scopes
`disable_comfy_compiler=True` around the patched H3 forward to bypass AIMDO
malloc-graph replay. This is a ComfyUI runtime allocator/replay workaround,
not a TorchInductor model compilation and not a change to the H3 attention
math.

## 30s six-hour deployment lifecycle incident

The replacement app was
`ref2va-memory-compiler-1080-30s-6h-20261221`, deployed at 18:41:01 local
time with `MODAL_WORKER_TIMEOUT_SECONDS=21600`. The fresh prompt was
`27e8c6f3-a922-4d7e-8008-b191ef500e8d`. It used the same 1920x1088 source,
`man_speak.mp3`, production graph, native `tensor_split(2)`, temporal-group
Score Bias, 4096-row query chunks, compiler workaround, Pika six-step lane,
AlignRestore node, and final original-audio mux contract.

The Modal dashboard call history proves the following sequence:

1. `/history/<prompt_id>` polling returned HTTP 200 approximately every
   10.9 seconds through `20:45:42`.
2. ComfyUI emitted `50% ... 3/6 [1:54:45<1:54:41, 2293.93s/it]` at
   `20:44:07`. This is the last sampler progress marker.
3. The next status request at `21:34:44` was a fresh `/queue` call with a
   `12.45s` startup phase. The replacement ComfyUI instance reported an empty
   queue and an empty history for the original prompt.
4. No completed `/history` entry, output descriptor, MP4, AlignRestore result,
   or muxed artifact exists in
   `runs/ref2va_memory_compiler_1080_30s_6h_20261221/`. The app was then
   explicitly stopped at `21:39:37`.

The app and dashboard streams contain no Python traceback,
`torch.OutOfMemoryError`, CUDA invalid-argument message, preemption message,
or heartbeat-timeout text. Therefore this run must not be recorded as a 30s
memory OOM. The confirmed failure is loss of the ComfyUI worker/container
after `3/6`; the exact platform termination reason is not preserved in the
app-level log stream.

The deployment configuration explains why the six-hour timeout did not
protect the render. The Modal function is a `serve` web endpoint; `/prompt`
returns quickly and ComfyUI performs the actual generation in its background
queue. Modal therefore does not see the denoising operation as one six-hour
function call. The dashboard showed `Timeout=21600`, but also
`Max retries=None`, `Min containers=None`, `Max containers=1`, and
`Scaledown window=900s`. The local controller was interrupted and the
dashboard shows no history calls after `20:45:42`; that leaves the web
endpoint idle from Modal's perspective even if ComfyUI is still computing.
The most likely lifecycle path is that the container was subsequently
reclaimed/replaced after the controller stopped polling. A host failure,
heartbeat failure, or other platform termination cannot be ruled out from the
retained app logs, but there is no evidence that the H3 memory path raised the
previous Score Bias or K/V OOM here.

## Required launch safeguards for another long run

The next 20–35s launch must keep the worker alive independently of the chat
controller and must treat the Modal web server as infrastructure, not as the
inference job itself:

- Set `scaledown_window` to at least the full expected wall time, preferably
  the same six-hour window, or set `min_containers=1` for the single-run app.
  The explicit completion watcher can still stop the unique app 60 seconds
  after completed history, downloaded MP4, ffprobe, AlignRestore, and mux
  verification.
- Run the local controller/watcher as a durable detached process that survives
  a chat-turn interruption. It must continue polling `/history` and record a
  transient-poll warning instead of disappearing silently.
- Capture the running Modal container ID before the prompt and poll the Modal
  dashboard/CLI container state. A container-ID change is a worker-replacement
  event, not a successful retry. Do not resubmit automatically, because a new
  ComfyUI instance has no in-memory history for the old prompt.
- Save Modal app logs plus system/container logs during the run. The app-level
  ComfyUI stream alone cannot distinguish a CUDA exception from a platform
  restart. If the worker disappears, preserve the prompt ID, last sampler
  marker, container ID, and exact termination evidence before any new launch.
- Treat `timeout=21600` as a ceiling for a Modal function call, not as a
  keep-alive for background ComfyUI work. A future architecture that needs
  Modal's durable timeout/retry semantics should wrap the complete ComfyUI
  inference in a Modal function and have that function wait for `/history`;
  the isolated detached launcher below implements that architecture for the
  next fixed-graph test.

## Detached job launcher

`modal_detached_job.py` adds the end-to-end job Function without changing the
production web-server deployment file. It reuses the same pinned image and
Volume, keeps native `tensor_split(2)`, and defaults to the tested memory path:

- `H3_MEMORY_OPTIMIZED=1`
- temporal-group Score Bias
- `H3_SCORE_BIAS_QUERY_CHUNK=4096`
- `H3_ATTENTION_QUERY_CHUNK=4096`
- non-contiguous native H3 Q/K/V views
- six-hour Modal function timeout, one container, no automatic retry, and a
  60-second post-completion scaledown window

The local entrypoint uploads the source and audio to a unique Volume directory,
calls `run_ref2va_job.spawn(...)`, writes the returned FunctionCall ID to a
local record, and exits. The remote Function starts ComfyUI, invokes the
existing `prod_script.py` against localhost, waits for completed history,
downloads and muxes the final video, validates it with `ffprobe`, and commits
the run evidence to the Volume. A local controller or chat session is therefore
not part of the inference lifecycle.

The launch command is:

```bash
cd optimization_repos/ComfyUI-H3-LipSync-Lab-memory-parity
modal run --detach modal_detached_job.py::launch \
  --source /absolute/path/to/source.mp4 \
  --audio /absolute/path/to/man_speak.wav \
  --duration 30 \
  --resolution 1920x1088
```

The launcher has passed local syntax, Ruff, Modal CLI argument parsing, and
registration checks. It has not yet been used to claim a new render result;
the first execution must still produce completed history, the downloaded MP4,
the saved manifest, the `ffprobe` report, and the existing quality review.

### Detached launcher bootstrap record

The first two detached submissions were stopped after remote startup failed
before ComfyUI initialization because the sibling `modal_deployment.py` source
mount was not importable during Modal Function bootstrap:

- `fc-01MACRNJRNM111J47TGBPG9TRN` — `ModuleNotFoundError: No module named
  'modal_deployment'`
- `fc-01MACRQKB77X4BKEMX1GPJ9XMG` — the same import failure

No inference, denoising, or GPU model load occurred in either call. The launcher
now adds `modal_deployment.py` explicitly to the job image and assigns that
image to `run_ref2va_job`; the failed ephemeral app records were stopped.

The corrected call is active:

- FunctionCall: `fc-01MACRTAAN3E1HAPBFC3EK1V90`
- app: `ap-9BKLZYtH5ioIAlbVnRIYKD`
- run id: `ref2va_memory_compiler_detached_30s_20261221_fix2`
- status: `running`, with ComfyUI ready at `2026-12-21T17:01:51Z`

This is launch evidence only. The run still requires completed history, a
downloaded MP4, AlignRestore, original-audio mux, `ffprobe`, and quality review
before it can be credited as a 30-second success.

This incident changes the next operational hypothesis, not the memory result:
the compiler/time-group path reached at least `3/6`, but the run is
inconclusive for 30s completion until the worker lifecycle is made durable.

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

## 704-class baseline mux defect found on 2026-12-22

The two RDJ 704-class baseline inferences completed successfully with the
correct source, Discord/Rap God WAVs, Pika H3 Flex six-step schedule, Score
Bias disabled, MelBand conditioning, and notebook-parity AlignRestore. The raw
ComfyUI MP4 for each case was 1248x704, 24 FPS, 107 frames, with a full 4.45s
audio stream. The staged WAVs were byte-for-byte identical to the intended
local inputs.

The delivered final MP4s were invalid: their AAC streams were only 1.664s even
though the video was 4.458333s. This was not an inference, lipsync, or model
duration failure. The bug was in `mux_original_audio`: the pinned Modal image
uses FFmpeg 5.1, and the combination of re-encoding the already-valid H.264
video with `-frames:v` while mapping the separate audio stream could terminate
the audio early. The runner validated only video frame count, so it incorrectly
marked both files complete.

The isolated Modal probe reproduced the behavior with the exact remote files.
Stream-copying the generated H.264 video and encoding only the supplied WAV
preserved the full audio stream. `mux_original_audio` now validates the source
audio, validates the raw video frame count before muxing, uses H.264 stream
copy with no `-frames:v`/`-r`/unbounded `apad` in the final mux, and validates
the final audio duration before writing a successful manifest. The baseline
manifest also now records `scheduler=manual_sigmas`, matching the submitted
graph.

The earlier 704-class files remain retained as failed delivery artifacts and
must not be used for quality comparison. Because the raw ComfyUI videos were
already complete, no inference rerun was necessary: the corrected deliveries
were produced by remuxing the saved raw video streams with the exact staged
WAVs and then passing the new audio-duration validation:

- `runs/rdj_704_pika6_baseline_discord_rapgod_20261222_retry2/discord/output/rdj_704_pika6_baseline_discord_fixed_audio.mp4`
- `runs/rdj_704_pika6_baseline_discord_rapgod_20261222_retry2/rapgod/output/rdj_704_pika6_baseline_rapgod_fixed_audio.mp4`

Both corrected artifacts are 1248x704, 24 FPS, 107 frames, with a 4.450000s
mono AAC stream and a 4.458333s video container duration. This repairs only
the delivery mux; it does not claim a new inference result.

## Fresh Discord baseline rerun after mux fix

At the operator's request, the Discord case was rerun once with the corrected
runner. This was a new inference, not a remux of the earlier defective file:

- Modal app: `ap-gq64o6RCAoS2n9OZIadFA9`
- Function call: `fc-01MAD2XWYA5TSGERB7J716RHBT`
- prompt: `66dd4cc2-0327-46b2-a539-f5145760407e`
- batch: `rdj_704_discord_baseline_muxfix2_20261222`
- completed ComfyUI time: `200.38s`
- steps: `6`; sampler: `lcm`; scheduler: `manual_sigmas`
- Pika H3 Flex LoRA: enabled at strength `1.0`
- Score Bias: disabled
- MelBand: enabled
- AlignRestore: `LipForcingNotebookPostprocess`
- final mux: stream-copy generated H.264 plus original Discord WAV

The downloaded artifact is
`runs/rdj_704_discord_baseline_muxfix2_20261222/output/`
`rdj_704_discord_baseline_muxfix2.mp4`. It probes as 1248x704, 24 FPS, 107
frames, 4.458333s video, and a complete 4.450000s mono AAC audio stream.

## Fresh RDJ + Discord Score Bias rerun

The matched Score Bias arm was then run as a separate Discord-only detached
job, using the same RDJ source, audio, 1248x704 resolution, six-step Pika
schedule, MelBand, coupling, mask, exact audio lock, and AlignRestore. The
only intended behavior-changing comparison variable was Score Bias enabled
through the memory-safe temporal-group implementation. The temporal grouping
was an internal memory change intended to preserve the production math and
output contract:

- Modal app: `ap-OtIdDdCeAUpYj93vS8hOY4`
- Function call: `fc-01MAD3DM0WW93HVH3RRTQFRG5J`
- prompt: `c6200674-c30e-410c-b3c8-e34dc76fd910`
- run id: `rdj_704_discord_scorebias_20261222`
- Score Bias: active, `bias=2.0`, `time_scale=8.0`
- runtime: `H3_MEMORY_OPTIMIZED=1`, temporal groups, query chunks `4096`
- confirmed trace: `rows=1078`, `keys=676`, `temporal_groups=32`,
  `max_group_rows=40`, `mask_rows=1`
- sampler: all `6/6`; ComfyUI execution time `209.33s`
- final app: stopped after artifact verification

The final artifact is
`runs/rdj_704_discord_scorebias_20261222/output/rdj_704_discord_scorebias.mp4`.
It probes as 1248x704, 24 FPS, 107 frames, 4.458333s video, and a complete
4.450000s mono AAC stream. This is a completed Score Bias output, not a
baseline remux.

The production-quality decision from this matched pair is a hard no on
baseline fallback. The operator found the Score Bias output to have the
perfect, accepted lipsync and the baseline output to have bad or insufficient
visible mouth motion. Baseline may remain a labeled diagnostic control, but it
must not be delivered merely because it avoids a Score Bias OOM. See
[`REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md`](REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md).

