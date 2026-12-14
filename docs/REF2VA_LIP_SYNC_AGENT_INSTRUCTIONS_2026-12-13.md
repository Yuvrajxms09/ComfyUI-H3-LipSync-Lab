# Ref2VA Lipsync Agent Instructions — Closed Current-Weight Branch

Read `REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md` before proposing any Ref2VA
lipsync work.
Read `MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md` before any explicitly
authorized runtime work; it locks the correct source contract, Volume, GPU,
Torch/CUDA versions, schema preflight, and no-restart rule.

## Current status — baseline only

The accepted dense Ref2VA path is the only production path. The operator-
requested cross-video score-bias comparison is historical and complete; its
results are retained only to document rejection. The native time-local
audio-key score-bias experiment is permanently closed, not a pending work item
and not permission for another comparison. Read
`REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md` before any runtime work. Never invoke
the score-bias runner, set `H3_SCORE_BIAS_*`, or use a score-bias identity
implementation to simulate a baseline.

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

The existing Hemsworth score-bias output is historical evidence only. It must
not be retained as a case-specific production alternative or used for future
selection.

## 2026-12-14 cross-chat lock

For the exact Modal image/dependency contract, known failure modes, RDJ
provenance, and the final stop rule, read
`REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`. Reuse the code-defined Modal
`image` only through a baseline-only runner. Do not invoke the historical
score-bias runner or set `H3_SCORE_BIAS_*`; if a baseline-only runner is not
available, stop before preflight. Do not use a generic/latest image, a new
CUDA profile, a second ComfyUI install, or an invented restart path.

Color correction is explicitly out of scope for current lipsync work. The
historical mild brightness/transfer shift is not a pending action and must not
consume Modal credits. Do not reopen it unless the operator explicitly asks
for a separate color task.

## Routine target-only baseline policy

For ordinary user-requested renders and singing/rap characterization outputs,
generate the target arm only. A neutral control is not a second production
candidate and should not be run by default. Use the accepted dense baseline
through a baseline-only runner. There is no score-bias switch for routine
output.

Use a neutral only for a separately authorized causal/engineering diagnostic
or an explicit operator request. This never authorizes a score-bias variant;
it only determines whether a diagnostic control is needed.
