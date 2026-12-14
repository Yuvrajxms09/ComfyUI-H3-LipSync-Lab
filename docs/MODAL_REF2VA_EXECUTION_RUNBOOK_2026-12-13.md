# Modal Ref2VA Execution Runbook and Provenance Lock

Status: **historical provenance only**. This document records completed runs
and runtime facts. It is not an executable score-bias runbook. The score-bias
controller and identity-wrapper path are permanently retired; future rendering
is baseline-only under `REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md`.

This is the provenance and recovery reference for the completed Ref2VA
investigation. It prevents future agents from selecting the wrong source,
resolution, Modal runtime, CUDA/Torch stack, or recovery path.

## Hard stop

The current-weight Ref2VA lipsync investigation is closed. Do not launch Modal
for another score, gate, routing, reference, residual, strength, block,
time-scale, or backend experiment. Reopen only for a new trained checkpoint,
matching trained audio adapter, new learned conditioning objective, or an
explicitly new model path.

The timestamped-transcript branch is closed. The manually timed V4-style
prompt probe was rendered with the correct transcript for the exact input audio
and rejected because it did not improve lipsync. No new transcript render is
recorded or authorized; do not reopen the branch without an explicit scope
change for new learned conditioning or a new model path.

Routine user-requested target renders are covered by the more specific
`REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`. They should use the
target arm only. The target-plus-neutral protocol in this document remains for
causal engineering tests and explicitly reopened experiments.

## Validated Modal runtime

The successful path reused the existing pre-populated Volume and private
ComfyUI API inside the Modal function:

- Volume: `hf-hub-cache-ref2va-lipsync`
- GPU: `RTX-PRO-6000` Blackwell Server Edition
- ComfyUI: `0.39.0`
- Python: `3.12.10`
- Torch: `2.10.0+cu130`
- Attention: dense/default PyTorch attention
- API: private `127.0.0.1:8188` inside the Modal function

Successful application ids:

- Hemsworth score-bias: `ap-Cqkzql7AJDiHUXkFNYY2Dy`
- Titanic score-bias: `ap-RJlwzwOtzzyytp0UwXpJ0G`
- Native observer: `ap-OF9ogxEN8OLo0O8mTaD0LD`

An app id is not runtime proof. Before any explicitly authorized future run,
require live `/system_stats`, `/queue`, and `/object_info` checks. The
Hemsworth `stats.json` proves ComfyUI `0.39.0`, Torch `2.10.0+cu130`, Python
`3.12.10`, and `cuda:0 NVIDIA RTX PRO 6000 Blackwell Server Edition`.

Those are the exact versions observed in the dated 2026-12-13 evidence above,
not a promise of a patch-level Python pin. The live 2026-12-14 direct-VHS
schema smoke reported Python `3.12.6` on the same Python `3.12` image family.
Future runs must verify `/system_stats` and record the observed patch version;
the operational contract is Python `3.12.x`, ComfyUI `0.39.0`, and Torch
`2.10.0+cu130`.

### Torch/CUDA image lock

The failed temporary runner used an image/core combination that did not match
the validated runtime. The corrected path pinned the Torch stack before
ComfyUI installation and used ComfyUI's Torch-preserving install behavior:

- `torch~=2.10.0`
- `torchao~=0.16.0`
- `torchvision~=0.25.0`
- `torchaudio~=2.10.0`
- `torchcodec~=0.10.0`
- PyTorch wheel index: `https://download.pytorch.org/whl/cu130`
- controller switch: `MODAL_PIN_COMFY_TORCH=true`

Do not silently upgrade/downgrade Torch, switch CUDA wheels, select a generic
fresh image, or install a second ComfyUI copy. If the live versions do not
match, stop before uploading or sampling.

### Restart lock

The existing Modal path has no reliable explicit restart workflow. Do not
invent a restart command, stop a live worker, or create a fresh runtime to
work around a dependency problem. Reuse the validated path or stop and report
the mismatch. A queued prompt, local commit, or app id is not evidence of a
completed run.

## Correct Hemsworth contract

The final replication used the normalized full portrait, not the raw download
and not the landscape derivative:

- source: `hemsworth_448x864_107f.mp4`
- source location: `runs/cloud_h3_hemsworth_high_quality_audio_batch_20261211/inputs/`
- video: `448x864`, 24 fps, 107 frames, 4.458333 seconds
- audio: `demoday15_first4s_32k_mono.wav`
- audio: PCM16 mono, 32000 Hz, 4.0 seconds

Hashes:

- source: `821c5b4dd7165bf55333545a24d3391d2394cacd5615aebea14cde183b2f5a3b`
- audio: `3803118cde9c77ef16277729e3b98b05eb55144cc8d641fbd05bd6c43de473a0`
- supplied accepted baseline: `2382fcec10e93de6683dcbefff9f951b0dd05f16a02b123edf20a024d2ce0cf6`

Never substitute the raw 462x868, 90-frame, 3.75-second portrait, the 576x320
Hemsworth derivative, a different/silent DemoDay audio file, or an implicit
crop/resize to satisfy another graph.

The wrong 576x320 attempt was aborted before GPU inference and produced no
history or quality result. The first correct-portrait attempt failed prompt
validation before sampling because the saved graph lacked newer coupling
fields. The corrected retry restored only these accepted semantic defaults:

- `audio_routing=global`
- `audio_time_window=0`
- `reference_routing=ref_img`

## Fixed graph and completed operation

Production settings stayed fixed:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`
- FP16 video VAE and FP32 audio VAE
- dense/default attention
- 25 steps, `res_multistep`, `simple`, denoise 1.0
- seed `424242`
- LipForcing latent mask and exact audio lock
- audio strength `.05`, reference strength `.15`
- normalized residuals, blocks `25..49`
- energy gate enabled, reference subtraction steps `0..100`
- no LoRA or acceleration adapter

Only one tensor operation changed:

```text
2.0 * exp(-0.5 * (abs(t_key - t_query) / 8.0)^2)
```

The bias was applied after H3 Q/K RMSNorm and RoPE, before native joint
softmax, only to editable target-video queries and `cond_audio` plus the first
160 target-audio time positions. The 18-position target-audio tail was
excluded. The Hemsworth worker logged:

- editable query rows: `799`
- biased audio keys: `640`
- additive mask: `[1, 1, 799, 27031]`
- target prompt: `43e50f01-71ba-43d1-a38d-48b13bd70d71`
- neutral prompt: `2710e1d8-4a0a-4d3b-b578-55fb2d4a7a66`
- target and neutral histories: completed
- target and neutral videos: downloaded

The Titanic run used the same fixed operation and production contract, with
`1325` editable rows, `640` biased audio keys, and mask shape
`[1,1,1325,23305]`. It was negative. The Hemsworth result was only a narrow
source-specific positive; neither result authorizes a sweep.

## Execution failures that must not be misread

1. Wrong 576x320 Hemsworth attempt: aborted before inference after the source
   contract was corrected. No quality result.
2. Correct portrait, first attempt: prompt validation failed because the saved
   graph lacked `audio_routing`, `audio_time_window`, and `reference_routing`.
   No history or video. This was a schema failure, not a model failure.
3. Corrected portrait retry: restored `global`, `0`, and `ref_img`, then
   completed target and same-seed neutral successfully.
4. Earlier native attention diagnostic: worker disappeared after prompt
   submission. Tracer bugs involving value-group indexing, full FP32 K/V
   copies, and callback handling were corrected; repeated smoke still lost the
   process. Logs did not prove hard OOM versus CUDA-kernel/process termination.
5. Streaming observer redesign: completed with native-parity error below
   `.00171` and supplied the clean weak/diffuse audio-mass evidence used to
   authorize exactly one score-level test.

Do not turn any failed preflight, worker loss, or schema error into a quality
claim. Do not solve it by changing the source, CUDA stack, graph semantics, or
runtime before re-establishing the validated contract.

## Output inventory

### V4-style prompt probe (2026-12-13)

Historical note: the old score-bias runner was reused with the validated Modal
image and Volume, but the behavior-changing implementation was replaced by an
identity shim. Both run manifests record `score_bias_enabled: false`,
`bias: 0.0`, and `time_scale: 0.0`; no score bias was intended to apply. These
are archived prompt-conditioning probe records, not baseline-run instructions.
The identity-wrapper transport is retired and must not be reused.

- DemoDay15 app: `ap-30yKJNrFI6s8RCWvxOO3g9`;
- Tom Cruise app: `ap-eAxNnWSeA4phxw7S6BpjPw`;
- DemoDay15 run root:
  `runs/ref2va_v4_prompt_baseline_hemsworth_20261213_demoday15/`;
- Tom Cruise run root:
  `runs/ref2va_v4_prompt_baseline_hemsworth_20261213_tom_cruise/`;
- each run completed target and same-seed neutral histories and downloaded both
  MP4s;
- labeled side-by-side media are stored as
  `baseline_vs_baseline_enhanced.mp4` in each run root.

The prompts used the correct timestamped transcript for the exact input WAVs.
The branch was rejected because the V4-style prompt did not improve lipsync
and introduced generic-motion/regression risk; it was not rejected for a
transcript timing error. Do not reopen this prompt branch. The visual/protocol
verdict is in `REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`.

Parent-workspace run record:

```text
runs/ref2va_score_bias_hemsworth_demoday_portrait_20261213_retry_schema/
  README.md
  metrics_summary.json
  FINAL_hemsworth_demoday15_accepted_baseline_vs_new_score_bias_target.mp4
  events/baseline_score_neutral_event_grid.jpg
  score_bias/target.mp4
  score_bias/neutral.mp4
  score_bias/stats.json
  score_bias/target_history.json
  score_bias/neutral_history.json
  score_bias/target_response.json
  score_bias/neutral_response.json
  score_bias/bias_config.json
  score_bias/hashes.json
```

Repository evidence is stored under `docs/evidence/`:

- `hemsworth_demoday15_baseline_vs_score_bias.mp4`
- `hemsworth_demoday15_event_grid.jpg`
- `hemsworth_metrics_summary.json`
- `hemsworth_bias_config.json`
- `hemsworth_runtime.json`
- `hemsworth_target_response.json`
- `hemsworth_neutral_response.json`
- `hemsworth_hashes.json`
- `titanic_bias_config.json`
- `titanic_bias_runtime.json`

The labeled comparison is explicitly `ACCEPTED BASELINE - Ref2VA` on the left
and `NEW TEST - score bias +2.0` on the right.

## Recovery protocol for a genuinely reopened run

Only after an explicit scope change:

1. Read `AGENTS.md`, the final audit, and this runbook.
2. Identify the normalized source/audio contract and compute hashes.
3. Reuse the existing validated Volume/runtime; do not restart or build a new
   CUDA image casually.
4. Verify `/system_stats`, `/queue`, and `/object_info` live.
5. Prove the expected coupling schema and packed layout before sampling.
6. Preserve the dense baseline and define one falsifiable tensor-level change.
7. Run target plus same-seed neutral only after validation passes.
8. Require completed histories and downloaded outputs; recover saved prompt ids
   before considering a rerun.
9. Generate exact-WAV event sheets using the documented PCM16/RMS protocol.
10. Review normal speed and +/-4 frames around events, including mouth,
    upper-face, background, identity, beard, teeth, tongue, and dark-mouth
    texture.
11. Record one falsifiable verdict, one next action, and update the ledger.

If any preflight check fails, stop. Do not change the source contract, CUDA
stack, graph, or runtime to force a prompt through.
