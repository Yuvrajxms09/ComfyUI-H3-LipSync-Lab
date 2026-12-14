# Ref2VA Lipsync Agent Instructions — Closed Current-Weight Branch

Read `REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md` before proposing any Ref2VA
lipsync work.
Read `MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md` before any explicitly
authorized runtime work; it locks the correct source contract, Volume, GPU,
Torch/CUDA versions, schema preflight, and no-restart rule.

## Current status

The accepted dense Ref2VA path is the production default. The operator-
requested cross-video baseline-vs-score-bias selection test is complete; its
fixed contract and results are in
`REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md`. The native
time-local audio-key score-bias experiment is complete: negative on Titanic,
and only a narrow source-specific positive on Hemsworth + DemoDay15. The
current-weight heuristic branch is closed; the result is not a pending work
item or permission for another comparison.

The transcript-related branch is closed as well. The manually timed V4-style
prompt probe is documented separately and rejected: it used the correct
transcript for the exact input audio, but added generic motion without a
lipsync gain and showed regression risk versus the accepted baseline. No new
transcript render is authorized. Reopening requires an explicit scope change
for new learned conditioning or a new model path.

## Do not run

Do not run any new current-weight heuristic experiment:

- score-bias amplitude, time-scale, or window sweeps;
- reference-key competition controls;
- per-block energy-gate refreshes or gate schedules;
- audio routing or nearest/window variants;
- residual gain, normalization, or reference-strength variants;
- arbitrary block/step schedules;
- generic attention backend, VAE, sampler, LoRA, crop, resolution, or mask
  changes. The only documented 2026-12-14 resolution exception was completed
  and is not an open sweep; read the direct-VHS and high-resolution audit
  documents before any future canvas request.

Do not open Modal, Colab, Chrome, or a new runtime merely to revisit these
ideas. Do not promote a result from aggregate MAE, filenames, tensor shapes,
or a visually plausible frame.

Do not run alternate transcript formats, ASR choices, timestamp precision,
prompt wording, or transcript segmentation sweeps. The transcript-related
branch is closed; these are not pending work items.

Do not promote or repeat the rejected V4-style prompt probe. The accepted dense
baseline remains the production reference.

## Reopening criteria

Reopen only for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. A reopened test must:

1. create a new dated run root;
2. preserve the accepted dense baseline;
3. use one falsifiable tensor-level change;
4. for any genuinely reopened test, define whether a neutral control is needed;
   routine target-only output does not require one, but causal or
   behavior-changing claims do;
5. require completed histories, downloaded outputs, exact-WAV event sheets,
   normal-speed review, and upper-face/background preservation;
6. record one verdict and one next action only.

The existing Hemsworth score-bias output may be retained as a case-specific
experimental alternative, but it is not the production default.

## 2026-12-14 cross-chat lock

For the exact Modal image/dependency contract, known failure modes, RDJ
provenance, and the final stop rule, read
`REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`. Reuse the code-defined Modal
`image` and existing runner; do not use a generic/latest image, a new CUDA
profile, a second ComfyUI install, or an invented restart path.

Color correction is explicitly out of scope for current lipsync work. The
historical mild brightness/transfer shift is not a pending action and must not
consume Modal credits. Do not reopen it unless the operator explicitly asks
for a separate color task.

## Routine target-only output policy

For ordinary user-requested renders and singing/rap characterization outputs,
generate the target arm only. A neutral control is not a second production
candidate and should not be run by default. Use the target-only Modal switch
`H3_SCORE_BIAS_ARMS=target` from
`REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`.

Require `H3_SCORE_BIAS_ARMS=target,neutral` only for a behavior-changing code
test, a causal engineering claim, or an explicit operator request. This
exception does not authorize another score-bias variant; it only determines
whether a diagnostic control is needed.
