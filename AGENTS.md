# Agent instructions for ComfyUI-H3-LipSync-Lab

Read these before changing the H3 lipsync node or proposing a render. A fresh
chat must start with the first document; it is the current operational
handoff, not a research prompt:

0. `docs/REF2VA_CURRENT_PRODUCTION_STATE_2026-12-21.md` (authoritative
   current lane and fresh-chat starting point)
   Immediately after it, read
   `docs/REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md`; its hard
   quality gate supersedes historical baseline-default wording.
1. `docs/REF2VA_FRESH_CHAT_HANDOFF_2026-12-16.md`
2. `docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`
3. `docs/REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md`
4. `docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`
5. `docs/REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md` (historical control lock)
6. `docs/REF2VA_FRESH_CHAT_START_HERE_2026-12-14.md`
7. `README.md`
8. `docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md`
9. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`
10. `docs/MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`
11. `docs/REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`
12. `docs/REF2VA_FINAL_BASELINE_MODAL_RUNBOOK_2026-12-13.md`
13. `docs/REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md`
14. `docs/REF2VA_SINGING_AUDIO_CASE_CATALOG_2026-12-13.md`
15. `docs/REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md` (historical only)
16. `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`
17. `docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`
18. `docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`
19. `docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`

## Current production override — Pika six-step + AlignRestore lane — 2026-12-21

The current production lane for this repository is the direct Ref2VA runtime
with Pika H3 Flex at six sampling intervals, native H3 packed-sequence MLP
execution, and the notebook-parity `LipForcingNotebookPostprocess`/AlignRestore
stage after VAE decode. This override supersedes the earlier no-postprocess
Pika experiment and older no-LoRA wording below; the dense 25-step no-LoRA
graph remains a diagnostic control only and is never a production fallback.

The deployment base is ComfyUI `v0.48.0` from the pinned
`Yuvrajxms09/ComfyUI-H3-Ref2VA` fork at revision
`de86439a7ae440f1b3c66da92987423c31cddee5`. Do not use `latest` or a full
stock checkout for this lane. Install the pinned fork, then run
`scripts/install_ref2va_v5_runtime.sh`; the installer copies the H3 overlay and
verifies the native `tensor_split(2)` path.
Apply the Exact Audio Lock mask-layout patch to that custom-node checkout.

The workflow JSON alone is not a runtime build. The active H3 model must have
the row-mask metadata seam and the native `tensor_split(2)` branch. Follow
`docs/REF2VA_V5_NON_MODAL_INSTALL_2026-12-19.md` and save live preflight,
completed history, downloaded output, and the run manifest before claiming
parity.

The operator-reviewed matched outputs show no observed lipsync-quality
regression from native `tensor_split(2)` relative to the earlier explicit
no-MLP patch. This is tested visual equivalence, not bitwise or phoneme-level
proof. The no-MLP patch is not the production runtime: it OOM'd on a tested
`1920x1088`, `10.0s` attempt, while native `tensor_split(2)` completed the
same 1080-class lane at `10.0s` and `15.0s`.

Native `tensor_split(2)` is already the H3 packed-sequence MLP optimization in
the pinned ComfyUI runtime. It is part of the ComfyUI model implementation,
not a workflow JSON option or a patch applied by `prod_script.py`. Do not
replace it with the historical explicit no-MLP path when reproducing the
production lane.

The current duration evidence is recorded in
`docs/REF2VA_PIKA_FLEX6_TENSOR_SPLIT_PRODUCTION_2026-12-20.md`. Treat `15s at 1080p`
and `20s at 720p` as longest successful tests, not hard limits. Do not declare
20s or 25s universally impossible: the dedicated 1080-class 20s and 25s tests
both OOM'd, as did the recorded 30s test, but each duration OOM is evidence for
that exact run and memory state, not a universal H3 ceiling. See
`docs/REF2VA_DURATION_LIMITS_2026-12-21.md` for the prompt IDs and allocation
evidence.

The next engineering objective is to unlock longer 1080-class renders in the
roughly 25–35 second range. Keep the complete production contract fixed while
testing duration. In particular, `LipForcingNotebookPostprocess`/AlignRestore
is mandatory in `prod_1.json` and must not be removed or bypassed; it improves
the delivered output and the runner rejects a production graph that omits it.

## Current decision — selected Score Bias 2 + AlignRestore lane

On 2026-12-17 the operator selected fixed Score Bias 2 plus the
notebook-parity `LipForcingNotebookPostprocess`/`AlignRestore` stage for
ordinary current-weight output. The dense native Ref2VA baseline remains a
diagnostic control/regression lane only and is never a production fallback.
Score Bias 2 was selected because it produces
stronger, more useful lip/jaw movement on difficult edge cases; on easier
videos the two lanes are generally neck-and-neck. The operator's RDJ
Discord/Despacito review judged Score Bias 2 materially more useful, while the
weak baseline comparison showed little or no visible lip movement. This is a
visual quality selection, not phoneme-level timing proof and not a claim that
Score Bias fixes Jude + Rap God.

### Hard quality gate: baseline is not an OOM fallback — 2026-12-22

The current production decision is documented in
`docs/REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md`. Baseline with
Score Bias disabled is allowed only as an explicitly requested, labeled
diagnostic/regression A/B. It must not be delivered or silently substituted
when Score Bias runs out of memory. The matched RDJ + Discord reruns produced
perfect, accepted operator-reviewed lipsync with Score Bias and bad or
insufficient visible mouth motion with baseline, despite holding the source,
audio, resolution, six-step Pika schedule, MelBand, mask, coupling, exact
audio lock, AlignRestore, and mux contract fixed. If Score Bias OOMs, fix the
memory use in that path; do not disable it to obtain a lower-quality completed
file.

Use only the fixed selected configuration documented in
`docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`. Do not run
score-bias amplitude, time-scale, routing, gate, reference, strength, block,
resolution, or backend sweeps. Do not use the retired one-shot controller,
temporary Modal workers, `--detach`, image rebuilds, or weight downloads.

### CEO speed priority and LoRA scope — 2026-12-19

The current engineering priority is reducing inference wall time without
regressing the selected lip-sync quality. Record ComfyUI execution time and
end-to-end local output-finalization time separately. Any optimization must be
an isolated A/B against the fixed selected lane with identical inputs,
duration grid, resolution, seed, and quality review.

All non-Pika LoRAs tried so far damaged natural mouth/teeth appearance,
including darker mouth interiors and altered lip/teeth contours; do not retry
them. Pika H3 Flex six-step is the current production speed/quality lane. The
dense 25-step/no-LoRA graph is a diagnostic regression control, never a
production fallback. Runtime optimizations
that do not alter the conditioning contract are preferred.

### Required speedup research tracks

The next optimization work must explicitly investigate these two references:

- [CodecOPSD](https://github.com/Kiteretsu77/CodecOPSD) — a MiniMax H3
  Ref2VA token-pruning system that drops redundant reference-condition tokens
  and uses an on-policy distilled LoRA. Its published Ref2VA results report
  about 70% fewer condition tokens and about 1.9x faster denoising on average,
  with larger gains in multi-reference/high-token cases. Its examples use the
  Pika H3 Flex path and therefore do not prove compatibility with this
  lipsync graph.
- [PhotoRoom H3 inference-speed report](https://www.photoroom.com/inside-photoroom/minimax-h3-video-inference-from-30-s-to-2-7-s)
  — documents compiled dynamic FP8, an AdaLN lookup table, sparse attention,
  Ulysses sequence parallelism, and parallel VAE decode/MP4 encoding. The
  report's headline numbers use H200 multi-GPU infrastructure and are not
  expected to transfer directly to the single persistent worker.

These are research directions, not permission to replace the production
workflow. CodecOPSD changes the reference-token sequence and requires its own
pruning/LoRA path; before any render, audit whether it preserves H3 audio rows,
`minimax_h3_video_rows_t`, exact audio lock, the LipForcing latent mask,
Score Bias coupling, MelBand conditioning, and notebook-parity AlignRestore.
Do not assume that a faster Ref2VA video is a faster or better lipsync video.

### CodecOPSD A/B rejection and preferred speed/quality candidate — 2026-12-19

The isolated CodecOPSD comparison is closed with both tested configurations
rejected. The operator found no lipsync improvement and bad output quality:

1. CodecOPSD Standard pruning + CodecOPSD reference-row LoRA at 25 steps.
2. Pika H3 Flex six-NFE + CodecOPSD Standard pruning + CodecOPSD LoRA.

Do not rerun either configuration without an explicit scope change. The
earlier **Pika H3 Flex six-NFE workflow without CodecOPSD** is the preferred
observed speed/quality balance. It remains an experimental candidate, not a
production promotion, and is recorded in
`docs/REF2VA_CODECOPSD_PIKA_AB_REJECTION_2026-12-19.md`.

The five retained target outputs are:

- RDJ + Despacito: `runs/ref2va_pika_flex6_rdj1080_jude_20261219/rdj_1080p_despacito/output/pika_flex6_target_01.mp4` — 1920x1088, 24 FPS, 4.458333 s, 422.8 s
- RDJ + Discord: `runs/ref2va_pika_flex6_rdj1080_jude_20261219/rdj_1080p_discord/output/pika_flex6_target_01.mp4` — 1920x1088, 24 FPS, 4.458333 s, 388.7 s
- RDJ + Rap God: `runs/ref2va_pika_flex6_rdj1080_jude_20261219/rdj_1080p_rapgod/output/pika_flex6_target_01.mp4` — 1920x1088, 24 FPS, 4.041667 s, 389.3 s
- Jude Bellingham + Rap God: `runs/ref2va_pika_flex6_rdj1080_jude_20261219/jude_bellingham_rapgod/output/pika_flex6_target_01.mp4` — 576x1024, 24 FPS, 4.041667 s, 101.4 s
- Jude Bellingham + Despacito: `runs/ref2va_pika_flex6_rdj1080_jude_20261219/jude_bellingham_despacito/output/pika_flex6_target_01.mp4` — 576x1024, 24 FPS, 4.458333 s, 102.0 s

The production lane remains dense 25-step Score Bias 2 plus notebook-parity
AlignRestore with no LoRA or acceleration adapter. Promoting the no-CodecOPSD
Pika candidate requires a matched A/B against that lane and the standard
visual lipsync, mouth/teeth, identity, audio timing, FPS, duration, mask,
postprocess, and completed-history gates.

For the PhotoRoom direction, profile the current request by stage first, then
evaluate only one change at a time. The useful candidates are Pika's reduced
step schedule, compiled/quantized denoiser execution, attention acceleration
that keeps text/audio rows exact, and decode/encode overlap. Ulysses requires a
multi-GPU execution design and is not a ComfyUI node setting. Sparse attention
must remain a separately labelled experiment because earlier sparse/backend
lanes are not part of the accepted production contract. CUDA graphs are not a
default candidate because H3 has variable clip and prompt shapes.

Every speed candidate must preserve the delivered original audio, requested
duration contract, native 24 FPS output, mask behavior, mouth/teeth quality,
and completed-output evidence. A speedup that changes articulation or produces
unnatural teeth is rejected even if its wall time is lower.

### Latest verified production output — 2026-12-19

The latest completed timing reference is the Park + Discord target run. It is
an ordinary selected-lane output, not a new parameter experiment:

- source: `man_park_v2v_test.mp4`
- audio: `discord_voice_first4p45_32k_mono.wav`
- worker: persistent Score Bias worker
- prompt: `b70df994-81c8-4ff9-8c2c-4ff79101beb7`
- output contract: `576x1024`, native `24 FPS`, `107` frames,
  `4.458333 s` video, original Discord audio muxed after inference
- conditioning graph: raw uploaded audio -> `MiniMaxH3AddGuide`/`cond_audio`;
  the same upload -> MelBand vocals -> `MiniMaxH3TimedAudio` ->
  `MiniMaxH3ExactAudioLock` for the target AV-latent audio path; the timed
  `frame_idx` also anchors AddGuide on the H3 timeline
- fixed lane: Score Bias `2.0`, time scale `8.0`, audio/reference `.05/.15`,
  blocks `25..49`, energy gate on, LipForcing mask, notebook-parity
  `LipForcingNotebookPostprocess`
- completion proof: completed ComfyUI history, downloaded MP4, and
  `run_manifest.json`
- timing: ComfyUI execution `313.929 s` (`5m 13.9s`); accepted submission to
  finalized local file approximately `5m 18s`
- visual verdict: pending operator review; do not treat completion as quality
  acceptance

The corresponding local archive is
`runs/ref2va_man_park_discord_score_bias2_melband_alignrestore_20261219/`.
Its `history.json` contains the execution timestamps; its manifest contains
the fixed-lane and media-contract proof.

### Additional known failure: Hemsworth + Discord

The operator reviewed Chris Hemsworth with the simple Discord audio and found
failed lipsync: the output largely reproduced the source video's existing
mouth/lip movement instead of following the supplied speech. This is a distinct
failure from the Rap God cases and must not be classified as only a 1080p or
difficult-audio problem.

- source and output resolution: `448x864`
- output: 24 FPS, 107 frames, 4.458333 s video
- run: `runs/ref2va_hemsworth_discord_score_bias2_melband_alignrestore_20261219/`
- prompt: `c197ea6e-6b17-48ab-bca5-9390a7a3e016`
- fixed settings: Score Bias `2.0`/time scale `8.0`, audio/reference `.05/.15`,
  blocks `25..49`, energy gate on, fixed zero-growth mask, exact audio lock,
  MelBand conditioning, and AlignRestore postprocessing

The source-dominance explanation is a hypothesis only. `reference_strength=.15`
scales the custom moving-reference subtraction residual; it is not a native
source-video-strength control. Do not start a strength sweep or claim root
cause from this case alone. A future diagnostic must compare completed source,
reference, and audio residual traces against a working Hemsworth audio case.

### New-chat speed-optimization checklist

Before proposing or running a speed change:

1. Read this file, the selected-lane document, and the 24-FPS production
   rejection document.
2. State one speed hypothesis and one changed runtime variable. Keep source,
   audio, duration grid, resolution, seed, graph, and quality settings fixed.
3. Record `execution_start` -> `execution_success` from ComfyUI history and
   separately record local final-output time. Do not use media duration as
   inference time.
4. Require completed history, downloaded media, `run_manifest.json`, and
   `ffprobe` output before comparing the result.
5. Review mouth/teeth texture, articulation, duration, FPS, and audio identity
   against the fixed reference. A faster but visibly worse output is a
   regression, not an optimization.

Do not use a rejected LoRA, change the production graph, or reopen the closed
30-FPS/strength/mask/resolution sweeps merely to chase speed. The only LoRA
branch that may be opened is a separately labelled Pika A/B.

The older 2026-12-13 cross-video selection is historical evidence, not the
current decision. It found Hemsworth and Titanic effectively tied and favored
baseline on two Tom Holland singing/rap cases because Score Bias movement was
broader rather than event-localized. The newer operator-reviewed edge cases
are the reason for selecting the fixed `2.0/8.0` lane now. The older RDJ
branch timed out before output and is not a quality result. Direct VHS remains
the canonical loader for new target-canvas graphs. Color/brightness work and
the transcript branch remain closed.

### 30-FPS rejection lock — 2026-12-18

The internal 30-FPS H3 lane is rejected for production. The completed short
RDJ + cleaned Rap God test used true 30-FPS generation with Score Bias 2 and
notebook-parity AlignRestore, but the operator found visible mouth/articulation
artifacts and judged it unusable. The extra frames made motion smoother without
improving audio-timed lip movement. Keep native 24 FPS as the production
contract and do not schedule another 30-FPS render unless the operator
explicitly reopens the question. Full provenance and the measured duration
metadata are in
`docs/REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md`.

### Dense baseline control comparison lock — 2026-12-15

Baseline controls and regression comparisons must use completed outputs whose
manifest proves native baseline behavior: `score_bias_enabled=false`,
`bias=0.0`, `time_scale=0.0`, identity/no-op implementation, and
`baseline_target` only. The selected ordinary lane instead requires
`score_bias_enabled=true`, fixed bias `2.0`, time scale `8.0`, and
`postprocess_node=LipForcingNotebookPostprocess`. Compare the two lanes only
when the exact source/audio contract and completed manifests are available.

Do not treat a queued prompt, filename, or directory as proof. Require
completed history, downloaded media, and manifest provenance for either lane.
The old score-bias comparison script and one-shot transport remain archival and
must not be run. If a requested case has no verified baseline control, report
that limitation rather than silently substituting another source or audio.

The singing/rap inputs are catalogued separately in the workspace run package
and are not ordinary-speech acceptance evidence. Before testing one, read the
singing/rap catalog and normalize the source/audio contract explicitly. For a
routine target render, run only the selected target arm; do not spend a second
GPU pass on a neutral control. Use the dense baseline only for controls. The
historical no-op transport exception remains valid only for already-validated
baseline behavior and requires its identity implementation and hard gate.

### Explicit runner exception recorded 2026-12-15

For the operator-authorized RDJ full-canvas batch, the proven working
transport was used with the score-bias operation disabled: `h3_score_bias_check.py`
plus `score_bias_identity.py`, `baseline_target` only, and saved values
`score_bias_enabled=false`, `bias=0.0`, and `time_scale=0.0`. This is labelled
**native baseline behavior — historical no-op transport**. It is not an active
score-bias result. The clean `h3_ref2va_baseline.py` runner was removed after
failing at first denoise with CUDA `invalid argument` and producing no MP4;
do not recreate or substitute it.

The completed batch ran Rap God 25 steps, cleaned Despacito 25 steps, then in
a separate Modal app cleaned Despacito 30 steps followed by 35 steps. The
first 30-step container exited 143 without an output; the retry completed both
using fresh roots and explicit long-runtime settings. Full paths, validation,
and the exact scripts are recorded in
`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`.

This is an explicit operator exception to the default score-bias lock, not a
reopening of score-bias research. Use this transport only when the operator
explicitly asks for this proven baseline-behavior path; keep the bias disabled
and require completed history plus downloaded MP4.

## Current MelBand production lane — 2026-12-18

Read `docs/REF2VA_MELBAND_SCORE_BIAS_ALIGNRESTORE_PRODUCTION_20261218.md` for
the current contract. MelBandRoFormer is now part of the canonical H3 API
workflow, not a separate preprocessing job. The submitted graph has two audio
paths from the same `LoadAudio` output:

```text
LoadAudio(raw input) ─────────────────────────────→ MiniMaxH3AddGuide
                                                    → cond_audio / positive guide

LoadAudio(raw input) → MelBandRoFormerSampler output 0 (vocals)
                     → MiniMaxH3TimedAudio
                     → MiniMaxH3ExactAudioLock
                        → target AV latent audio path
                        → final output audio path
```

The production runner is
`scripts/run_ref2va_persistent_score_bias_melband_alignrestore.py`. It loads
the checked-in workflow, stages source video and original audio, applies the
native 24-FPS duration contract, submits fixed Score Bias 2, waits for
completed history, and muxes the original uploaded audio into the delivered
MP4. MelBand vocals are used on the timed/locked AV-latent path and are never
delivered as the final soundtrack. The raw uploaded waveform separately enters
`MiniMaxH3AddGuide` as `cond_audio`; the current graph has not isolated whether
that raw-guide versus MelBand-locked split contributes to any failure case.
The runner intentionally does not perform live `/object_info` validation; the
checked-in workflow is the source of truth.

The MelBand checkpoint is
`diffusion_models/MelBandRoformer_fp16.safetensors` from
`Kijai/MelBandRoFormer_comfy`, stored in Volume
`hf-hub-cache-ref2va-lipsync`. Keep the H3 checkpoint, VAEs, mask, seed,
coupling, Score Bias 2, and AlignRestore settings fixed. Do not run strength,
routing, resolution, FPS, or score-bias sweeps.

The older standalone findings remain in
`docs/REF2VA_MELBAND_AUDIO_PREPROCESSING_2026-12-13.md` as historical evidence
only. They must not override this production lane.

The validated Modal contract is fixed at Volume
`hf-hub-cache-ref2va-lipsync`, GPU `RTX-PRO-6000`, ComfyUI `0.39.0`, Python
`3.12.x`, Torch `2.10.0+cu130`, and dense/default attention. Historical
2026-12-13 artifacts report Python `3.12.10`; the live 2026-12-14 direct-VHS
schema smoke reported `3.12.6`. Treat the patch version as runtime evidence,
not a stable image contract, and verify `/system_stats` before every
explicitly authorized run. The correct
Hemsworth source is `hemsworth_448x864_107f.mp4` at 448x864, 107 frames; never
substitute the raw 462x868 source or the 576x320 derivative. Do not restart a
Modal worker or create a fresh CUDA image to work around a mismatch. The
production runner intentionally does not perform live `/system_stats`,
`/queue`, or `/object_info` preflight; deployment ownership is responsible for
installing the checked-in workflow's required runtime and assets.

For any explicitly authorized paired run, the prepared audio and source-video
timeline must have matching effective durations. Trim overlong audio at the H3 boundary;
pad short audio only with trailing silence; never time-stretch, loop, or send a
longer original file through Exact Audio Lock. Record each fitted-audio hash.

Do not start Modal, Colab, Chrome, or another GPU render for current-weight
score-bias, reference-key competition, energy-gate, routing, residual,
strength, block, time-scale, sampler, VAE, LoRA, crop, resolution, mask, or
backend variants. The historical cross-video baseline-vs-score-bias selection
test is closed and is not an exception. Do not infer a new mechanism from a
plausible frame, filename, tensor shape, equal file size, or aggregate MAE.

Do not run a timestamped-transcript experiment, alternate prompt format,
transcript sweep, ASR variant, timestamp precision variant, or segmentation
variant. The transcript-related branch is closed after the rejected V4-style
probe; reopening requires an explicit scope change involving new learned
conditioning or a new model path.

## Operator-authorized resolution exception — 2026-12-14

The operator reopened one narrow resolution question: can the accepted Ref2VA
workflow produce a true lower-resolution H3 canvas without silently relying on
the untouched source latent? This was not permission for generic resolution,
crop, mask, VAE, sampler, strength, or backend sweeps.

Two separately documented paths were involved:

1. **Historical ImageScale source-fit path.** The Tom Holland smoke and RDJ
   follow-up are recorded in
   [`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md`](docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md).
   This path resizes the source-preservation branch before VAE encoding,
   keeps native face alignment, resizes the returned mask, and leaves the
   native reference branch intact. It is valid provenance, but it is not the
   preferred future loader path.
2. **Direct VHS path.** The completed operator-authorized follow-up is the
   current canonical operational loader for new target-canvas graphs. It uses
   normal `VHS_LoadVideo` with explicit 32-aligned dimensions and wires its
   `IMAGE` directly to Ref2VA reference video, LipForcing, and source VAE.
   See [`docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`](docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md)
   for the exact setup and resolution contract.

The direct VHS output must never be connected to `GetVideoComponents.video`:
official `GetVideoComponents` expects native `VIDEO`, while VHS returns
`IMAGE`. The first draft failed validation for exactly this reason. The
corrected direct-VHS graph also keeps VHS embedded audio disconnected and uses
the exact fitted external WAV through `MiniMaxH3ExactAudioLock`.

The direct VHS preference is about one consistent target-resolution image
tensor across H3 image branches. It is not a claim of better lipsync than the
native graph, and it is not a fix for the unresolved high-resolution quality
problem. For the full audit and stop rule, read
[`docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`](docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md).

For a routine target-only output, require a completed target history and
downloaded MP4. Require a same-seed neutral only for a causal or
behavior-changing claim, an explicitly requested control, or a diagnostic
whose interpretation depends on it. Do not post-resize a high-resolution
render and call it a lower-resolution H3 test.

### Resolution result — 2026-12-14

The operator stopped the first Tom Holland smoke after the deployed runtime
failed before denoising at `LipForcingMask` frame 90 when the detector was fed
`288x160` frames. The failure was `Face not detected`; it was not a model
quality result and produced no video. The safe graph pattern is native face
alignment followed by resizing only the returned mask, while the source
preservation frames are resized before VAE encoding.

The operator then authorized the higher-quality RDJ source. The historical
ImageScale workflow `examples/ref2va_rdj_halfres_source_fit_api.json` completed
on the existing deployed pinned function and produced `960x544`, 24-fps,
107-frame output with the cleaned Despacito-after-3s audio. The later direct
VHS workflow also completed at `960x544`; its separate provenance is in the
direct-VHS document. The operator judged the lower-resolution RDJ result
better than the earlier higher-resolution RDJ Despacito output. Preserve the
completed outputs as references, but do not infer that every resolution or
source will improve and do not start a sweep.
The exact history, output, event sheets, and visual assessment are in
`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md` and the dated local
run directory.

The same workflow also completed on the RDJ source with the cleaned Rap God
vocal at `960x544`, prompt id
`931b2782-50ca-4126-8ff2-a583f6a1cb13`. Its MP4 is recorded under
`runs/ref2va_resolution_rdj_halfres_rapgod_20261214/`. The shorter cleaned
vocal was fitted to the exact H3 duration with trailing silence only. This is
an output/provenance record, not a new quality verdict or permission to start
an audio/resolution matrix.

### Resolution/crop invariant — ImageScale source-fit path — 2026-12-14

The historical RDJ ImageScale half-resolution graph preserves the full source
frame; it does not crop the video. `resolution_source_frames` uses built-in ComfyUI `ImageScale`
with `crop=disabled`, `lanczos`, and an explicit `960x544` canvas before
`VAEEncode`. The LipForcing detector still runs on native source frames for
face-alignment reliability; only its returned mask is resized with
`nearest-exact` and `crop=disabled`. The native reference-video branch remains
the original source tensor. These branches are intentionally separate from the
lower-resolution sampler input.

Do not describe this ImageScale result as exact aspect-ratio preservation. The source is
`1920x1080` (16:9); exact half would be `960x540`, but `540` is not divisible
by 32. `960x544` is the next 32-aligned height, so the full frame is uniformly
stretched vertically by `544/540 = 1.007407` (about `0.74%`). No source pixels
are removed. This is the accepted full-content, grid-constrained canvas, not a
crop. The older `1920x1072` output came from feeding `1920x1080` directly into
the H3 VAE, whose spatial-grid preparation removed 8 vertical pixels; that is
not what happens after the explicit `ImageScale` in the new workflow.

The local implementation proof is `ComfyUI/nodes.py:1892-1922` plus
`ComfyUI/comfy/utils.py:1140-1166`: only `crop="center"` narrows the input;
`crop="disabled"` interpolates the complete input directly to the requested
width and height. Future resolution changes must state explicitly whether they
accept grid-constrained stretch, implement letterbox/padding, or intentionally
crop. Never silently resize or crop the source, and never claim exact aspect
preservation for `960x544`.

The direct VHS path has a different geometry contract: normal VHS uses
center-fit cropping before Lanczos resize. The measured crops were 4 source
pixels per side for Tom `576x320 → 1248x704` and 7 per side for RDJ
`1920x1080 → 960x544`, with no top/bottom crop. Use the direct VHS document
for that path; do not transfer the ImageScale “no source pixels removed” claim
to it.

## Reopening the branch

Only reopen for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. Any such experiment must preserve the accepted baseline, use a new
dated run root, define one falsifiable change, run the explicitly authorized
target arms, and record completed histories, outputs, exact-WAV event sheets,
preservation metrics, and one final verdict. The current five-pair selection
matrix is historical evidence only. It does not authorize another score-bias
target, comparison, or neutral/control run.

## Fresh-chat continuation lock — 2026-12-14

Read `docs/REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md` before touching a runner.
It is the authoritative continuation record for the exact validated Modal
image/dependency contract, previous execution mistakes, RDJ provenance, and
the current stop decision.

The timestamped transcript was correct for the exact input audio. Its V4-style
prompt branch was rejected because it did not improve lipsync and introduced
generic-motion/regression risk, not because the transcript was inaccurate.
Do not reopen that branch.

Use only the code-defined `image` in `modal-comfyui/comfyui.py` through
`../scripts/run_ref2va_historical_noop_baseline.py` or a reviewed sequential
wrapper: Volume
`hf-hub-cache-ref2va-lipsync`, GPU `RTX-PRO-6000`, ComfyUI `0.39.0`, Python
`3.12.x` (verify the live patch version), Torch `2.10.0+cu130`, and
`COMFY_PROFILES=h3`. Do not invoke the underlying
`modal-comfyui/h3_score_bias_check.py` transport directly or hand-copy any
`H3_SCORE_BIAS_*` variables; the wrapper sets the hard no-op marker, identity
implementation, and `baseline_target` arm. If the wrapper is unavailable,
stop before preflight and report the tooling mismatch. Do not use a generic
latest image, another CUDA/GPU profile, a second ComfyUI install, or an
invented restart path. The current-weight heuristic search is closed; a new
trained checkpoint, matching adapter, or learned conditioning path is needed
for a new research branch.

### Direct VHS_LoadVideo target result — 2026-12-14

`VHS_LoadVideo` returns `IMAGE`; wire it directly to Ref2VA reference video,
LipForcing, and source VAE, never to `GetVideoComponents.video`. The H3 profile
already includes VideoHelperSuite. Tom cleaned Despacito completed at
`1248x704`; Tom `288x160` failed at LipForcing face detection; RDJ cleaned
Despacito completed at `960x544`. Do not infer a quality improvement from
execution alone or start a resolution sweep. See
`docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`.

The measured VHS center-fit crop is only horizontal: Tom loses 4 source pixels
per side at `1248x704`, RDJ loses 7 per side at `960x544`, and neither loses
top/bottom content. Direct VHS is the canonical operational loader for new
target-canvas graphs because one target-resolution IMAGE feeds the reference,
LipForcing, and source-VAE branches. Keep dimensions 32-aligned; document the
crop and do not call it exact aspect preservation or a lipsync-quality proof.
The pinned Colab setup and compatibility patch are in
`docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`. The complete
higher-resolution limit and documentation audit are in
`docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`.

## Consolidated results and current input inventory — 2026-12-15

The complete current ledger is
[`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md).
Read it before describing a result, selecting a source, or writing a new
runner. It reconciles the recent 720/1080 canvases, RDJ and Chris Evans
comparisons, the 1504x1088 and 1248x704 VHS cases, the 30-second Discord
outputs, the longer cleaned audio inventory, and the historical transport
provenance.

Important corrections carried into the ledger:

- `score_bias/` is not a classification. Inspect the saved manifest. The
  recent Chris Evans cleaned-Despacito pair, RDJ 960x544 pair, 2026-12-15
  direct-VHS Despacito cases, and 30-second Discord cases are baseline only
  where their manifests show `score_bias_enabled=false`, `bias=0.0`, and
  `time_scale=0.0`.
- RDJ 1248x704/1920x1088 artifacts, the older 1920x1072 RDJ Despacito
  artifact, Chris Evans Rap God native artifacts, and the Tom Holland loop
  smoke have active or historical score-bias provenance and are not baseline
  evidence. Do not use them to make a production or resolution claim.
- The successful sequential batch scripts explain historical provenance, but
  they still call the retired `h3_score_bias_check.py` transport with an
  identity shim. Do not invoke them for a new run. If the baseline-only Modal
  transport is unavailable, stop before preflight.
- The timestamped transcript was correct for the exact WAV and was rejected
  only on output quality/regression. Color correction is out of scope.
- 704/768-class output remains the practical quality range. High-resolution
  H3 execution is possible, but the evidence supports a case-dependent
  quality envelope, not a single proven 1080p bug or permission for a sweep.

The fixed baseline, exact Modal image/volume/GPU/Torch contract, direct
`VHS_LoadVideo` wiring, audio-duration rules, known failures, and all current
input/output paths are maintained in that ledger. Update it together with
this file if a future authorized baseline render completes.

### Modal setup and runner reality

The exact weight bootstrap is `../modal-comfyui/scripts/populate_ref2va_volume.py`.
It uses Hugging Face `snapshot_download` and the Modal `huggingface-secret` to
populate the `hf-hub-cache-ref2va-lipsync` Volume with the Ref2VA/Qwen/VAEs,
LipForcing mask, and detector assets. The code-defined image and dependency
setup is `../modal-comfyui/comfyui.py`.

The clean runner `../modal-comfyui/h3_ref2va_baseline.py` was deleted after
aborting at first denoise with native CUDA `invalid argument` and producing no
completed MP4. The recent successful baseline-behavior outputs were produced
by the historical batch scripts via `h3_score_bias_check.py` plus
`score_bias_identity.py`; their saved no-op manifests prove the attention
behavior was unchanged. The controller now hard-fails before Modal image
creation unless `H3_SCORE_BIAS_NOOP_BASELINE=1`,
`H3_SCORE_BIAS_NOOP_RUNNER=historical_noop_scheduler_v1`, the approved identity
implementation, an existing prompt file, and `baseline_target` only are
present. The exact setup order,
environment, failure logs, and input/audio catalogue are in
`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`.

The actual recent batch entrypoints were
`../scripts/run_ref2va_four_despacito_vhs_baselines_20261215.py` and
`../scripts/run_ref2va_two_long_discord_baselines_20261215.py`. They ran
sequentially and waited for a completed MP4 before starting the next case.
For any new source video/audio pair, use
`../scripts/run_ref2va_historical_noop_baseline.py` with a reviewed direct-VHS
graph template and a new empty run root. It accepts arbitrary 32-aligned
canvas/step values while forcing the same no-op contract and writing a
manifest; do not call the Modal controller directly.
Section 12 of the consolidated ledger is the required output-analysis
procedure: classify the manifest, prove completed history and `ffprobe`, use
the exact WAV event sheets, use geometry-appropriate regional metrics, and
review the full video plus event windows at normal speed. RMS/MAE are not
phoneme or lipsync scores.

The optional Pika H3 Flex native Ref2VA adapter is documented in Section 13 of
the ledger. It is staged separately with
`../modal-comfyui/scripts/populate_pika_ref2va_lora.py`, has now completed an
isolated six-NFE target-only experiment on Hemsworth, and is not part of the
baseline. The operator reports that both the Hemsworth + Discord and Hemsworth
+ Rap God failures were visually fixed by the Pika six-step bundle. This is
not yet a causal LoRA-only result or production acceptance; the adapter and
the six-step sampler changed together, and matched Pika neutral controls have
not been run. Keep the result separately labelled and use
`docs/REF2VA_PIKA_HEMSWORTH_RESULT_AND_MECHANISM_2026-12-19.md` as the
mechanism/evidence record. Do not mix it into the baseline or generalize it to
the known 1080-class problem without a controlled comparison.

### RDJ cleaned Despacito partial-run boundary — 2026-12-15

The operator identified the first clear high-resolution problem at about
1.4 seconds. For a future targeted run, use old frame 34 at 24 fps
(`1.416667 s`): discard old frames 0..33 and retain frames 34..106, giving a
new 73-frame H3 timeline (`73 % 17 == 5`). Trim the exact fitted WAV at the
same boundary, regenerate LipForcing on the shortened source, and re-index
the H3 timeline from local frame 0. Never reuse the full-clip mask, latent, or
time metadata. Keep the approved dense baseline fixed and do not run this
segment until explicitly authorized. Full details are in
`docs/REF2VA_RDJ_DESPACITO_PARTIAL_RUN_2026-12-15.md`.

Do not add cutoff decisions for other comparison cases to this instruction
until the operator identifies their bad section.
