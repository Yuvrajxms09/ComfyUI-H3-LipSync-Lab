# Agent instructions for ComfyUI-H3-LipSync-Lab

Read these before changing the H3 lipsync node or proposing a render:

1. `README.md`
2. `docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md`
3. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`
4. `docs/MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`
5. `docs/REF2VA_MODAL_TARGET_ONLY_BASELINE_RUNBOOK_2026-12-13.md`
6. `docs/REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md`
7. `docs/REF2VA_SINGING_AUDIO_CASE_CATALOG_2026-12-13.md`

## Current decision

The current-weight MiniMax H3 Ref2VA lipsync heuristic investigation is
closed. The dense accepted Ref2VA workflow remains the production default.
The fixed native time-local audio-key score-bias test was negative on Titanic
and only a narrow source-specific positive on Hemsworth + DemoDay15. It is not
a global replacement. One explicitly authorized text-conditioning experiment
remains conditional: append a correctly verified timestamped transcript to the
historical prompt and test it once with target plus same-seed empty-audio
neutral. A manually timed V4-style prompt probe was completed and rejected: its
timing did not match the exact WAV, it did not improve lipsync, and it added
generic motion/regression risk; see
`docs/REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`.
Do not promote or repeat that output.

The singing/rap inputs are catalogued separately in the workspace run package
and are not ordinary-speech acceptance evidence. Before testing one, read the
singing/rap catalog and normalize the source/audio contract explicitly. For a
routine user-requested target render, run only the target arm; do not spend a
second GPU pass on a neutral control. The target-only Modal switch is
`H3_SCORE_BIAS_ARMS=target` and is documented in the target-only runbook. Use
`H3_SCORE_BIAS_ARMS=target,neutral` only when making a causal/engineering
claim, validating a behavior-changing patch, or when the operator explicitly
asks for the control. Do not launch a matrix or sweep because the assets are
available.

The validated Modal contract is fixed at Volume
`hf-hub-cache-ref2va-lipsync`, GPU `RTX-PRO-6000`, ComfyUI `0.39.0`, Python
`3.12.10`, Torch `2.10.0+cu130`, and dense/default attention. The correct
Hemsworth source is `hemsworth_448x864_107f.mp4` at 448x864, 107 frames; never
substitute the raw 462x868 source or the 576x320 derivative. Do not restart a
Modal worker or create a fresh CUDA image to work around a mismatch. Require
live `/system_stats`, `/queue`, and `/object_info` proof before any explicitly
authorized future run.

Do not start Modal, Colab, Chrome, or another GPU render for current-weight
score-bias, reference-key competition, energy-gate, routing, residual,
strength, block, time-scale, sampler, VAE, LoRA, crop, resolution, mask, or
backend variants. Do not infer a new mechanism from a plausible frame,
filename, tensor shape, equal file size, or aggregate MAE.

Do not run the timestamped-transcript experiment until the exact WAV transcript
has been independently verified, the dated run root is prepared, and the
Modal preflight in the execution runbook passes. Do not run alternate prompt
formats or transcript sweeps.

## Reopening the branch

Only reopen for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. The sole current-weight exception is the one planned timestamped
transcript test described above. Any such experiment must preserve the
accepted baseline, use a new dated run root, define one falsifiable change,
run target plus same-seed neutral controls, and record completed histories,
outputs, exact-WAV event sheets, preservation metrics, and one final verdict.
