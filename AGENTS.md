# Agent instructions for ComfyUI-H3-LipSync-Lab

Read these before changing the H3 lipsync node or proposing a render:

1. `README.md`
2. `docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md`
3. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`

## Current decision

The current-weight MiniMax H3 Ref2VA lipsync heuristic investigation is
closed. The dense accepted Ref2VA workflow remains the production default.
The fixed native time-local audio-key score-bias test was negative on Titanic
and only a narrow source-specific positive on Hemsworth + DemoDay15. It is not
a global replacement.

Do not start Modal, Colab, Chrome, or another GPU render for current-weight
score-bias, reference-key competition, energy-gate, routing, residual,
strength, block, time-scale, sampler, VAE, LoRA, crop, resolution, mask, or
backend variants. Do not infer a new mechanism from a plausible frame,
filename, tensor shape, equal file size, or aggregate MAE.

## Reopening the branch

Only reopen for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. Any reopened experiment must preserve the accepted baseline, use a
new dated run root, define one falsifiable tensor-level change, run target plus
same-seed neutral controls, and record completed histories, outputs, exact-WAV
event sheets, preservation metrics, and one final verdict.
