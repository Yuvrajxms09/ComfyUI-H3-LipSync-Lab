# Ref2VA fresh-chat start here — 2026-12-14

This is the first document a new agent should read. It is an operational
handoff, not a new research plan. It states what is finished, what is
production, what is rejected, and what must not be repeated.

For the newest source/audio inventory and the saved Chris Evans 720p/1080p
inputs, read [`REF2VA_FRESH_CHAT_HANDOFF_2026-12-14.md`](REF2VA_FRESH_CHAT_HANDOFF_2026-12-14.md)
first. The paste-ready Colab installer is
[`../colab_setup_ref2va_vhs_baseline.py`](../colab_setup_ref2va_vhs_baseline.py);
it installs setup only and does not queue inference.

For the complete 2026-12-15 result matrix, longer-audio inventory, input
catalogue, historical runner provenance, and baseline classification rules,
also read [`REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md).

## One-sentence status

The selected ordinary-output lane is fixed Score Bias 2 plus notebook-parity
`LipForcingNotebookPostprocess`/`AlignRestore`; the dense native MiniMax H3
Ref2VA workflow remains the control/regression reference; direct
`VHS_LoadVideo` is the canonical operational loader for new target-canvas
graphs; and the native high-resolution quality problem has no proven
single-code fix.

Read `REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md` for the
current selection, fixed values, manifests, and exact run evidence. The
baseline-only lock below is historical control/transport provenance, not the
selected ordinary-output policy.

## Read in this order

1. `AGENTS.md` in this repository.
2. This file.
3. `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md` for the full Modal and
   provenance record.
4. `docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`
   for the loader, crop, and high-resolution conclusions.
5. `docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md` for the exact direct-VHS
   graph and completed outputs.
6. `docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md` for the
   newer 720/1080 and long-duration result ledger.
7. `docs/REF2VA_FINAL_BASELINE_MODAL_RUNBOOK_2026-12-13.md` and
   `docs/REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md` before any
   explicitly authorized target render.

The older dated audits and runbooks are evidence records. If a historical
document says “planned,” “pending,” or “do not run VHS,” check the current
selection document and 2026-12-14 documents above. The older score-bias
selection matrix is historical, while the fixed 2026-12-17 Score Bias 2 +
AlignRestore lane is explicitly selected; the narrow direct-VHS test was later
completed.

## What is already complete

### Shared production settings and selected lane

Keep these native Ref2VA settings fixed for both the selected lane and its
baseline control:

```text
checkpoint: minimax_h3_ref2va_pruned_int8_convrot.safetensors
video VAE: minimax_h3_video_vae_fp16.safetensors
audio VAE: minimax_h3_audio_vae_fp32.safetensors
attention: dense/default PyTorch attention
steps: 25
sampler: res_multistep
scheduler: simple
denoise: 1.0
seed: 424242
LipForcing: enabled
exact audio lock: enabled, overflow_policy=error
coupling: audio .05, reference .15, blocks 25..49
normalization: enabled
energy gate: enabled
reference routing: ref_img
audio routing: global
reference subtraction steps: 0..100
LoRA/acceleration adapter: none
```

For ordinary target output, use the selected persistent Score Bias 2 runner
with `bias=2.0`, `time_scale=8.0`, and
`LipForcingNotebookPostprocess`/pinned `AlignRestore`. For a baseline
comparison or regression control, use the persistent baseline runner with
`score_bias_enabled=false` and the same postprocessor. Do not change the
checkpoint, VAE, attention backend, mask geometry, sampler, strength, block
range, or prompt format for either lane.

### Closed current-weight research branches

- Native time-local score/logit bias: tested with a fixed operation; no
  repeatable event-localized production improvement. Rejected as a global
  replacement.
- Reference-key competition, gate refresh, routing/window variants, residual
  normalization/gain, strength schedules, block schedules, generic backend
  swaps, LoRA/acceleration paths, and FL2VA substitutions: closed or rejected.
- Timestamped transcript/V4-style prompt probe: the transcript was correct for
  the exact WAV; the prompt branch was rejected because it did not improve
  lipsync and introduced generic-motion/regression risk.
- Color/brightness issue: documented as a separate probable VAE/output issue;
  explicitly out of scope. Do not spend GPU credits on color correction.

Do not reopen these branches without a new trained checkpoint, matching audio
adapter, learned conditioning objective, or genuinely new model path.

### Audio cleanup finding

MelBandRoFormer is a standalone preprocessing step, not an H3 graph node. The
cleaned vocal was visibly better than raw audio for Tom Holland + Rap God, while
Hemsworth + DemoDay15 was approximately a near-tie. Treat this as a qualified
music/rap preprocessing finding, not a universal improvement. Preserve raw and
cleaned provenance whenever a new music case is explicitly requested.

### Resolution and loader work

Two lower-resolution paths were tested and must be kept distinct:

1. **Historical ImageScale source-fit path:** built-in
   `ImageScale(crop="disabled")` resizes the source-preservation branch before
   VAE encoding; native frames remain on the face detector and native reference
   branch. It preserves all source pixels but makes `1920x1080 → 960x544`
   approximately `0.74%` taller than exact half because `540` is not a 32-grid
   height.
2. **Canonical direct VHS path:** normal `VHS_LoadVideo` emits `IMAGE` and the
   same target-resolution image feeds Ref2VA reference video, LipForcing, and
   source VAE. It is operationally cleaner because those image branches share
   one canvas. When both custom dimensions are set, normal VHS center-fits and
   crops the small excess strip required by aspect mismatch: measured crop is
   4 source pixels per side for Tom `576x320 → 1248x704` and 7 per side for
   RDJ `1920x1080 → 960x544`; no top/bottom crop was observed.

The direct VHS path must not feed `GetVideoComponents.video`: that node expects
native `VIDEO`, while VHS returns `IMAGE`. Do not use `VHS_LoadVideoFFmpeg` or
`VHS_LoadVideoPath` for this contract. Do not connect VHS embedded audio; keep
the exact external fitted WAV on `LoadAudio → MiniMaxH3TimedAudio →
MiniMaxH3ExactAudioLock`.

Completed direct-VHS evidence:

- Tom Holland + cleaned Despacito: `1248x704`, completed target;
- Tom Holland at `288x160`: failed before denoising at LipForcing face
  detection; no quality conclusion;
- RDJ + cleaned Despacito: `960x544`, completed target;
- The direct-VHS Tom `1376x768` graph remained prepared-only. Separately, the
  2026-12-14 ImageScale/native-canvas cleaned-audio matrix completed Tom
  `1376x768` and Leo `768x768` outputs; it found near-tied timing, not a new
  phoneme-level improvement.

Direct VHS is a workflow/consistency decision, not proof of better phoneme
accuracy. The exact graph, dependency pins, installer, and crop contract are
in [`REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`](REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md)
and [`../colab_setup_ref2va_vhs_baseline.py`](../colab_setup_ref2va_vhs_baseline.py).

## Higher-resolution issue: exact current conclusion

The problematic native high-resolution Despacito output is not explained by a
confirmed single software bug.

Confirmed:

- feeding `1920x1080` directly to the H3 VAE produced `1920x1072`; the VAE
  spatial grid removed 8 vertical pixels;
- a separate native `1920x1088` render completed, proving that current H3 can
  execute and decode a near-native canvas;
- high- and lower-resolution runs used the same RTX PRO 6000 and dense
  PyTorch attention, with no observed resolution-triggered backend switch;
- higher canvas sizes sharply increase target-video rows while audio row counts
  and audio clocks stay fixed, increasing attention workload and changing the
  learned operating conditions.

Not proven:

- that native audio keys are under-selected at high resolution;
- that later blocks overwrite useful audio;
- that the 8-pixel crop alone causes the lipsync regression;
- that CUDA, Torch, the attention backend, or VHS is the root cause.

There is no valid high-resolution native rotated-Q/K attention trace on the
actual editable mouth rows that isolates one of those mechanisms. The only
defensible conclusion is a high-resolution quality/conditioning envelope
problem plus a separate latent-grid dimension issue. Do not spend more GPU
credits on loader or resolution sweeps.

## Modal: selected lane and baseline-control paths

Use only the existing code-defined image and the persistent workers. The
selected ordinary-output path and its exact manifest proof are documented in
`REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`. The baseline-
only path below is retained for controls and historical transport provenance:

Execution correction: the clean `modal-comfyui/h3_ref2va_baseline.py` transport
was attempted and failed at first denoise with native CUDA `invalid argument`;
it produced no completed history or MP4. The recent successful baseline-
behavior outputs came from the historical `h3_score_bias_check.py` transport
with `score_bias_identity.py` and a saved no-op manifest. That is how those
outputs were actually run, but it is not a clean runner and remains retired.
Do not describe the clean runner as proven or silently reuse the historical
transport. The exact failure and setup distinction are in the 2026-12-15
current ledger.

```text
image definition: /Users/yuvraj/Desktop/minimax_h3/modal-comfyui/comfyui.py
runner: intended clean transport, currently blocked by the documented CUDA abort
weight bootstrap: ../modal-comfyui/scripts/populate_ref2va_volume.py
Volume: hf-hub-cache-ref2va-lipsync
GPU: RTX-PRO-6000
ComfyUI: 0.39.0
Torch: 2.10.0+cu130
attention: dense/default
profile: COMFY_PROFILES=h3
```

The image is built from Python `3.12`; verify the live patch version through
`/system_stats` rather than assuming `3.12.10` or `3.12.6`. Do not use a
generic/latest image, another CUDA/GPU profile, another ComfyUI installation,
or an invented restart path. Do not stop or redeploy a live worker to solve a
dependency mismatch.

Before queueing any explicitly authorized render:

1. verify live `/system_stats`, `/queue`, and `/object_info`;
2. verify the exact H3 node schemas and graph input basenames;
3. stage a flat remote input directory with only the exact source/audio
   basenames;
4. fit audio to the actual H3 timeline at PCM16 mono 32 kHz—trim only the
   tail or add trailing silence, never stretch or loop;
5. save graph, stats, queue, schemas, baseline manifest, hashes, and prompt
   request before submission;
6. require completed `/history/<prompt_id>` status and a downloaded MP4;
7. verify output dimensions, frame count, duration, and soundtrack with
   `ffprobe`.

For routine target output use only the fixed persistent Score Bias 2 plus
AlignRestore runner. Do not invoke `h3_score_bias_check.py`, use
`score_bias_identity.py`, set ad-hoc `H3_SCORE_BIAS_*` values, or interpret a
`score_bias/` directory as proof. Use the baseline-only transport only for a
control/regression comparison; if the requested persistent runner is
unavailable, stop before preflight. Use a neutral only for a causal/
behavior-changing claim or an explicit request.

## Correct source contracts

Do not substitute similarly named files:

- Hemsworth: normalized `hemsworth_448x864_107f.mp4`, not the raw 462x868 or
  576x320 derivative;
- Tom Holland: `tom_holland_576x320_107f.mp4`;
- Titanic Leo: `titanic_leo_576x576_107f.mp4`;
- RDJ: `rdj_iron_man_quote_1920x1080_24fps_107f.mp4` for the 2026-12-14
  lower-resolution work.

Read the singing/rap catalog for exact audio filenames, fitted derivatives,
hashes, and duration contracts. The source video’s embedded audio must not
replace the supplied exact WAV.

## What counts as evidence

A queued prompt, app id, local commit, plausible graph, filename, equal file
size, or visually plausible single frame is not run evidence. A claim requires
completed history, downloaded output, exact input-audio provenance, and normal-
speed review. Metrics and event sheets are localization/preservation evidence,
not phoneme scores.

If the request is only documentation, do not open Modal, Chrome, Colab, or a
new runtime. If the request is routine output, use the fixed baseline and the
existing path. If the request proposes a new quality improvement, stop and
state the one falsifiable hypothesis and changed tensor operation before any
GPU work.

## Remote repository rule

Documentation and custom-node changes for this project belong in:

`https://github.com/Yuvrajxms09/ComfyUI-H3-LipSync-Lab`

Push to `main` only after `git diff --check`, status review, and a clean
documentation validation. Do not push these docs to the separate production
archive repository unless the operator explicitly requests that different
destination.
