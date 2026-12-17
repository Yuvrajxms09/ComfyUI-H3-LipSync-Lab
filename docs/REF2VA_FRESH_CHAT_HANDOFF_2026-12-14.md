# MiniMax H3 Ref2VA fresh-chat handoff — 2026-12-14

This is the current continuation handoff for a new agent. It is an execution
handoff, not permission to render. Start by reading this file and the linked
baseline/VHS documents completely.

> **Superseded operational policy — 2026-12-17:** This dated handoff preserves
> the 2026-12-14 baseline/VHS evidence and transport failures. It is not the
> current ordinary-output selection. Use
> [`REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`](REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md)
> for ordinary output: fixed Score Bias 2 plus notebook-parity
> `LipForcingNotebookPostprocess`/`AlignRestore`. The dense baseline remains
> available as a control/regression path.

For the complete 2026-12-15 output matrix, input/audio inventory, historical
score-bias-versus-baseline classification, and the exact future-run contract,
read [`REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md).
That ledger is documentation only and does not authorize a new render.

## Current state

The accepted production path is the dense native Ref2VA baseline with the
fixed LipForcing mask and exact audio lock. Current-weight score bias,
reference competition, routing, gate, residual, LoRA, FL2VA, transcript, and
generic resolution experiments are closed. Do not reopen them.

The canonical graph loader is normal `VHS_LoadVideo`. Use its single `IMAGE`
output for all three image branches:

```text
VHS_LoadVideo.IMAGE
  -> MiniMaxH3ReferenceToVideo.ref_videos.ref_video_0
  -> LipForcingMask.images
  -> source-preservation VAEEncode.pixels
```

Do not connect that output to `GetVideoComponents.video`; `GetVideoComponents`
expects native `VIDEO`. Do not use `VHS_LoadVideoFFmpeg` or
`VHS_LoadVideoPath`. Keep VHS embedded audio disconnected and use the exact
external WAV through:

```text
LoadAudio -> MiniMaxH3TimedAudio -> MiniMaxH3ExactAudioLock
```

Use both VHS custom dimensions as 32-aligned target-canvas values. Normal VHS
center-fits when both are specified, so record any small aspect-ratio crop.
Do not call this exact aspect preservation or a lipsync improvement by itself.

## Fixed baseline

```text
checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE: minimax_h3_video_vae_fp16.safetensors
audio VAE: minimax_h3_audio_vae_fp32.safetensors
attention: dense/default
steps: 25
sampler: res_multistep
scheduler: simple
denoise: 1.0
seed: 424242
LipForcing: enabled
Exact Audio Lock: enabled, overflow_policy=error
coupling: audio .05, reference .15, blocks 25..49
energy gate: enabled
reference routing: ref_img, subtraction steps 0..100
audio routing: global
LoRA/adapter: none
score/logit bias: absent
```

## Colab execution instructions

The paste-ready installer is
[`../colab_setup_ref2va_vhs_baseline.py`](../colab_setup_ref2va_vhs_baseline.py).
It assumes `/content/ComfyUI` and `/content/LipForcing`, replaces only the six
managed custom-node directories, installs the pinned dependencies, downloads
the four H3 model files, installs the fixed LipForcing mask and detector
assets, and applies the Exact Audio Lock mask-layout patch. It does not launch
ComfyUI or queue a render.

After the cell completes:

1. Restart only the existing ComfyUI launcher cell in the same Colab runtime.
2. Re-run the existing `get url`/Cloudflare launcher cell if its endpoint
   changed; do not create a second runtime or notebook server.
3. Verify `/system_stats`, `/queue`, and `/object_info` through the current
   Cloudflare URL.
4. Confirm the live schemas expose `VHS_LoadVideo`, `LipForcingMask`,
   `MiniMaxH3ExactAudioLock`, and the accepted coupling node.
5. Only then stage the requested source/audio files and queue an explicitly
   authorized target render.

The Colab cell is setup-only. It must not be treated as proof that inference
ran; require completed history and downloaded MP4 output for every run.

## Modal execution instructions

If the operator explicitly requests Modal, use only the existing code-defined
image in `modal-comfyui/comfyui.py`, Volume `hf-hub-cache-ref2va-lipsync`, GPU
`RTX-PRO-6000`, ComfyUI `0.39.0`, Torch `2.10.0+cu130`, and dense/default
attention. Use a baseline-only transport. Never invoke or emulate the retired
score-bias runner. Verify live `/system_stats`, `/queue`, and `/object_info`
before submission. Do not restart a worker or create a new CUDA image to solve
a setup mismatch.

## Chris Evans source videos saved for later

The original user-provided files remain at:

```text
/Users/yuvraj/Downloads/chris_evans_720p_trimmed.mp4
/Users/yuvraj/Downloads/chris_evans_1080p_trimmed.mp4
```

Those are 30-fps source trims. The H3-ready copies already saved in the dated
run package are the files to use later:

| Label | Saved input | Geometry | Contract |
|---|---|---:|---|
| Chris Evans portrait 720 | `runs/ref2va_vhs_chris_evans_native_20261214/inputs/chris_evans_720p_4p45_24fps.mp4` | `720x1280` | 24 fps, 107 frames, 4.458333 s |
| Chris Evans portrait 1080 | `runs/ref2va_vhs_chris_evans_native_20261214/inputs/chris_evans_1080p_4p45_24fps.mp4` | `1080x1920` | 24 fps, 107 frames, 4.458333 s |

Do not overwrite these inputs. Make a new dated run directory for a future
render and preserve the original files, fitted WAV, graph, schemas, prompt,
history, and output together.

The prior Chris Evans run README is
`runs/ref2va_vhs_chris_evans_native_20261214/README.md`. Its historical output
folders contain `score_bias` in their names because of the old transport; that
directory name is provenance only. Future runs are baseline-only.

## Cleaned audio already saved

These exact cleaned, H3-ready 32-kHz mono PCM16 files are available:

| Label | Path | Duration |
|---|---|---:|
| Rap God cleaned vocal | `runs/ref2va_melband_clean_rap_god_20261213/rap_god_vocals_32k_mono.wav` | 4.040813 s |
| Despacito cleaned vocal, from 3 s | `runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav` | 4.450000 s |
| DemoDay15 cleaned vocal | `runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav` | 4.450000 s |
| AUK English cleaned vocal | `runs/melband_long_audio_clean_20261214/auk_en_1_28s/en_1_vocals_32k_mono.wav` | 28.000000 s |
| AUK English D cleaned vocal | `runs/melband_long_audio_clean_20261214/auk_en_d_23p88/en_d_vocals_32k_mono.wav` | 23.880000 s |
| `man_speak` cleaned vocal | `runs/melband_long_audio_clean_20261214/man_speak_24p88/man_speak_24p88_vocals_32k_mono.wav` | 24.880000 s |
| `man_speak` cleaned vocal | `runs/melband_long_audio_clean_20261214/man_speak_25p85/man_speak_25p85_vocals_32k_mono.wav` | 25.853875 s |
| `man_speak` first-30-s cleaned vocal | `runs/melband_long_audio_clean_20261214/man_speak_30s/man_speak_first30s_vocals_32k_mono.wav` | 30.000000 s |

The raw source audio files and the separate MelBand cleaning records remain in
the workspace. MelBand is an audio-only preprocessing step; it is not added to
the H3 graph. Preserve raw and cleaned provenance when a future music/rap
render is explicitly requested.

No verified cleaned Love2, Umbrella, or `output (8)_extracted` file was found
in the current cleaned-audio inventory. Do not invent one or label an ordinary
fit derivative as MelBand-cleaned.

## Future-run rule

For now, do not run anything. When the operator later requests a render, ask
which of the two saved Chris Evans sources and which exact cleaned/raw audio to
use, fit only to the H3 duration by trimming the tail or adding trailing
silence, and use the fixed baseline above. Routine target output does not need
a neutral control. A neutral is reserved for a new causal/engineering claim
or an explicit request.

Every future run must save: source/audio hashes, graph, live schemas, queue and
system stats, prompt id, completed history, output MP4, `ffprobe` metadata, and
one concise visual verdict. Do not claim a run from a queued prompt or a local
graph alone.

## 2026-12-14 Cloudflare Chris Evans Despacito attempt

The operator-authorized target-only baseline attempt used the provided
Cloudflare server
`https://divisions-ebook-diane-insertion.trycloudflare.com`, the cleaned
Despacito vocal
`runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav`,
and the saved Chris Evans 720p/1080p sources. The shorter exact 4.45-second
audio timeline was selected for both 107-frame, 24-fps videos; no stretching,
looping, score bias, LoRA, or Modal transport was used.

The live preflight passed for the direct `VHS_LoadVideo` graph, H3 checkpoint,
FP16 video VAE, FP32 audio VAE, LipForcing, exact audio lock, accepted coupling,
dense baseline sampler, and output nodes. The 720p prompt
`15197f59-96df-4325-857e-71587834c3c4` was accepted with empty `node_errors`
and `/queue` showed it running. Cloudflare then returned HTTP 502
`origin_bad_gateway` while polling `/history`. After recovery, `/queue` was
empty but `/history/{prompt_id}` returned `{}`, with no completed history or
downloaded MP4. The 1080p prompt was never submitted.

This is an execution/transport failure with no quality verdict; the API cannot
distinguish GPU OOM, worker crash, or server restart. Exactly one next test is
authorized: after a fresh live server session/URL passes `/system_stats`,
`/queue`, and `/object_info`, resubmit the same 720p baseline graph once and
require completed history plus a downloaded MP4 before attempting 1080p.

## 2026-12-14 Cloudflare Chris Evans Despacito attempt, server 2

The operator then provided
`https://trailer-duty-universities-florists.trycloudflare.com`. Its live
schemas and model choices passed the required baseline checks. The same
target-only 720p graph was submitted with prompt
`22ec0fd3-e2eb-4c26-b07d-5dd7485d0a04`; the response was accepted with empty
`node_errors`, and the queue showed it running. Repeated Cloudflare
`502 origin_bad_gateway` responses then prevented history retrieval. The
operator requested that polling stop. No completed history or MP4 was
verified, and the 1080p prompt was not submitted.

The pasted Colab launcher log adds one concrete fact: the process running
`/content/ComfyUI/main.py` exited with `SIGABRT` from the launcher subprocess.
That identifies an origin-process abort, but not its native cause; the log
does not prove OOM, CUDA failure, or a particular node error. The recorded
failure is
`runs/ref2va_vhs_chris_evans_cloudflare_despacito_baseline_20261214_server2/720p/failure.json`.

The operator then requested Modal. A separate baseline-only transport was
added at `modal-comfyui/h3_ref2va_baseline.py`; it does not import score-bias
code, set score-bias variables, patch attention scores, add a LoRA, or alter
the approved graph. It reuses the code-defined H3 image/profile, the
`hf-hub-cache-ref2va-lipsync` Volume, `RTX-PRO-6000`, ComfyUI `0.39.0`, and
Torch `2.10.0+cu130`.

The 720p prompt
`8563b9ac-78ea-46e3-9fb6-40b06d0e86aa` was accepted with empty
`node_errors`. Live `/system_stats`, `/queue`, and `/object_info` passed, and
the worker loaded the approved checkpoint and both VAEs. At the first denoise
initialization, the ComfyUI process aborted with native
`c10::AcceleratorError: CUDA error: invalid argument` from
`CUDAMallocAsyncAllocator.cpp:206`; the Modal-side history poll then saw a
connection reset. No completed history or MP4 exists. The worker log and full
trace are in
`runs/ref2va_vhs_chris_evans_modal_baseline_20261214_720p/worker.log` and
`error.txt`.

This is a Modal runtime failure, not a graph/schema failure. The exact
approved graph, source, audio, image, Volume, GPU, ComfyUI version, and Torch
version were used. Exactly one next action is authorized: identify the
minimal runtime difference between this baseline container and the previously
working Modal execution path, then rerun the same 720p graph only after that
single cause is falsified or fixed. Do not use the retired score-bias runner
or interpret its old outputs as baseline evidence.
