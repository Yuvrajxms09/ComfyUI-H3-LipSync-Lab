# Ref2VA Lipsync Agent Instructions — Closed Current-Weight Branch

Read `REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md` before proposing any Ref2VA
lipsync work.
Read `MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md` before any explicitly
authorized runtime work; it locks the correct source contract, Volume, GPU,
Torch/CUDA versions, schema preflight, and no-restart rule.

## Current status

The accepted dense Ref2VA path is the production default. The native
time-local audio-key score-bias experiment is complete: negative on Titanic,
and only a narrow source-specific positive on Hemsworth + DemoDay15. The
current-weight heuristic branch is closed.

One explicit exception remains conditional: a single corrected
timestamped-transcript prompt experiment described in
`REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md`. The manually timed
V4-style prompt probe is documented separately and is rejected: it added
generic motion without a lipsync gain and showed regression risk versus the
accepted baseline. It ran before exact WAV verification and is not valid
evidence for the transcript hypothesis. A corrected test may proceed only after
the exact WAV transcript is verified and Modal preflight passes.

## Do not run

Without an explicit scope change, do not run:

- score-bias amplitude, time-scale, or window sweeps;
- reference-key competition controls;
- per-block energy-gate refreshes or gate schedules;
- audio routing or nearest/window variants;
- residual gain, normalization, or reference-strength variants;
- arbitrary block/step schedules;
- generic attention backend, VAE, sampler, LoRA, crop, resolution, or mask
  changes.

Do not open Modal, Colab, Chrome, or a new runtime merely to revisit these
ideas. Do not promote a result from aggregate MAE, filenames, tensor shapes,
or a visually plausible frame.

Do not run alternate transcript formats, ASR choices, timestamp precision,
prompt wording, or transcript segmentation sweeps. The transcript test is one
fixed appended prompt section, one target, and one same-seed empty-audio
neutral control.

Do not promote or repeat the rejected V4-style prompt probe. The accepted dense
baseline remains the production reference.

## Reopening criteria

Reopen only for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. A reopened test must:

1. create a new dated run root;
2. preserve the accepted dense baseline;
3. use one falsifiable tensor-level change;
4. run target plus same-seed neutral controls;
5. require completed histories, downloaded outputs, exact-WAV event sheets,
   normal-speed review, and upper-face/background preservation;
6. record one verdict and one next action only.

The existing Hemsworth score-bias output may be retained as a case-specific
experimental alternative, but it is not the production default.

## Routine target-only output policy

For ordinary user-requested renders and singing/rap characterization outputs,
generate the target arm only. A neutral control is not a second production
candidate and should not be run by default. Use the target-only Modal switch
`H3_SCORE_BIAS_ARMS=target` from
`REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`.

Require `H3_SCORE_BIAS_ARMS=target,neutral` only for a behavior-changing code
test, a causal/audio-specific engineering claim, or an explicit operator
request. This exception does not reopen the rejected score-bias branch; it
only determines whether a diagnostic control is needed for the authorized
experiment.
