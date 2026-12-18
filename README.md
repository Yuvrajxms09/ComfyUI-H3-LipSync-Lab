# ComfyUI-H3-LipSync-Lab

## External engineering handoff

For a production integration team, start with
[`docs/REF2VA_PRODUCTION_HANDOFF.md`](docs/REF2VA_PRODUCTION_HANDOFF.md).
It identifies the required H3 runtime changes, custom nodes, LipForcing
assets, Exact Audio Lock, model files, workflow contract, inference runners,
and the optional Modal reference environment. It also separates required
integration inputs from local research history and generated artifacts.

## Ref2VA lipsync investigation status

For a new chat or agent, start with
[`docs/REF2VA_FRESH_CHAT_START_HERE_2026-12-14.md`](docs/REF2VA_FRESH_CHAT_START_HERE_2026-12-14.md).
It is the current operational handoff: completed work, fixed production
settings, rejected branches, exact Modal path, direct-VHS behavior, and stop
conditions.

The active ordinary-output lane is documented in
[`docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`](docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md).
It uses the fixed persistent Score Bias 2 worker (`bias=2.0`, temporal scale
`8.0`) followed by `LipForcingNotebookPostprocess` and pinned `AlignRestore`.
The dense baseline plus the same postprocessor remains the control/regression
lane. The older baseline-only lock is retained as historical control and
transport provenance; it does not override the 2026-12-17 operator selection.

The current-weight Ref2VA lipsync investigation is complete. The older
baseline-vs-score-bias selection matrix remains historical evidence; the fixed
2026-12-17 Score Bias 2 + AlignRestore selection is recorded separately in the
selected-lane document above. The complete
hypothesis ledger, native tensor-path findings, Modal provenance, Titanic and
Hemsworth score-bias results, final comparison media, and future-agent stop
rule are documented in
[`docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md`](docs/REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md).
The exact validated Modal Volume, GPU, Torch/CUDA pins, source-video contract,
failed-attempt record, prompt ids, output inventory, and preflight/recovery
rules are in
[`docs/MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md`](docs/MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md).

The dense accepted Ref2VA workflow remains the fixed comparison reference. The
fixed Score Bias 2 + AlignRestore lane is selected for ordinary output because
it gives stronger movement on difficult edge cases, while easier cases are
generally neck-and-neck. Do not reopen current-weight score, gate, routing,
reference, residual, strength, block, time-scale, or backend sweeps. The
comparison contract is in
[`docs/REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md`](docs/REF2VA_BASELINE_VS_SCORE_BIAS_VIDEO_SELECTION_2026-12-13.md).
The historical planned scope was five source/audio pairs, baseline plus score
bias for each; the completed result has four usable pairs because the native
RDJ branch timed out before output. It is not a future work item.
A material improvement requires
new learned conditioning, a matching trained audio adapter/checkpoint, or a new
model path.
The timestamped-transcript prompt test is complete and closed; it used the
correct transcript for the exact input audio and was rejected on output
quality, not transcript accuracy. Its historical record is documented in
[`docs/REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md`](docs/REF2VA_TIMESTAMPED_TRANSCRIPT_EXPERIMENT_2026-12-13.md).
A manually timed V4-style prompt probe was run on the correct Hemsworth portrait
with DemoDay15 and Tom Cruise audio and is **rejected**: it did not demonstrate
a lipsync improvement and added generic motion/regression risk. The complete
record is in
[`docs/REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md`](docs/REF2VA_V4_PROMPT_PROBE_RESULTS_2026-12-13.md).
It does not reopen any score/gate/routing sweep.

An optional standalone MelBandRoFormer audio-preprocessing path is documented
in [`docs/REF2VA_MELBAND_AUDIO_PREPROCESSING_2026-12-13.md`](docs/REF2VA_MELBAND_AUDIO_PREPROCESSING_2026-12-13.md).
It produced a clear visual win on the Tom Holland + Rap God case by cleaning
the vocal input before the unchanged Ref2VA baseline. The Hemsworth + DemoDay15
cleaned run completed but was a near-tie in matched-frame review, so the result
is a qualified music/rap preprocessing finding, not a universal model claim.
MelBand runs separately; it is not part of the H3 graph.

One operator-authorized resolution test is documented in
[`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md`](docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md).
The portable graph
[`examples/ref2va_tom_holland_halfres_source_fit_api.json`](examples/ref2va_tom_holland_halfres_source_fit_api.json)
adds the built-in ComfyUI `ImageScale` node before the source-preservation VAE
and LipForcing branches, then generates a true `288x160` H3 canvas. This is a
single controlled exception to the closed resolution branch, not permission
for resolution or crop sweeps.
The RDJ follow-up completed successfully at `960x544` with native face
alignment and a resized mask; the operator judged it better than the earlier
higher-resolution RDJ Despacito output. Its portable graph is
[`examples/ref2va_rdj_halfres_source_fit_api.json`](examples/ref2va_rdj_halfres_source_fit_api.json).
The same graph also completed on the cleaned Rap God vocal at `960x544`; the
dated local run ledger records its exact fitted-audio and Modal provenance.
The `960x544` graph uses `ImageScale(crop=disabled)` on the full `1920x1080`
source before VAE encoding, so it preserves all source content rather than
cropping. It is not mathematically exact 16:9: `544` is the next 32-aligned
height above exact half-height `540`, producing only about `0.74%` vertical
stretch. The full geometry audit and the old `1920x1072` VAE-crop distinction
are documented in
[`docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md`](docs/REF2VA_RESOLUTION_OUTPUT_CANVAS_TEST_2026-12-14.md).

The later operator-authorized direct `VHS_LoadVideo` test is documented in
[`docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md`](docs/REF2VA_VHS_DIRECT_CANVAS_TEST_2026-12-14.md).
That graph is now the canonical operational loader for new target-canvas
graphs because one target-canvas `IMAGE` feeds the reference-video, LipForcing,
and source-VAE branches. Normal VHS center-fits and therefore removes only the
measured small horizontal edge strips when the source and target aspects
differ; it is not a proof of better lipsync. The exact wiring, pinned node
revisions, H3 mask compatibility patch, and one-cell Colab installer are in
[`docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md`](docs/REF2VA_VHS_BASELINE_WORKFLOW_2026-12-14.md)
and [`colab_setup_ref2va_vhs_baseline.py`](colab_setup_ref2va_vhs_baseline.py).
The full documentation audit, including the unresolved higher-resolution
quality problem and the exact stop rule, is in
[`docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md`](docs/REF2VA_DOCUMENTATION_AUDIT_AND_HIGH_RESOLUTION_LIMIT_2026-12-14.md).

The consolidated 2026-12-15 results ledger is
[`docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`](docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md).
It is the source of truth for the newer 720/1080 and direct-VHS outputs,
longer audio files, tested source videos, baseline-run preparation, Modal
runtime contract, historical score-bias provenance corrections, and the
baseline-control continuation rules.

The 2026-12-17 selected-lane evidence and exact 17-case batch are recorded in
[`docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md`](docs/REF2VA_SCORE_BIAS2_ALIGNRESTORE_SELECTED_LANE_2026-12-17.md).

Output-neutral MiniMax H3 instrumentation for comparing a good-lip-sync Ref2VA trajectory with a source-preserving FL2VA/source-latent trajectory.

Its trace mode is output-neutral. The separate `MiniMax H3 Audio/Reference
Coupling` node is an explicitly experimental model patch: it adds a bounded
audio residual only on editable target-video rows and can subtract either
Ref2VA moving-reference rows or, for native FL2VA experiments, frozen endpoint
`cond` rows. It is not part of the approved production graph.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Yuvrajxms09/ComfyUI-H3-LipSync-Lab.git
```

Restart ComfyUI after cloning. The pack has no third-party Python dependencies beyond ComfyUI and PyTorch.

It was developed against ComfyUI v0.39.0 and requires the native MiniMax H3 implementation with packed-layout metadata, DiT block replacements, sampler wrappers, and `comfy_api.latest` custom-node support.

## Node

`MiniMax H3 AV Internal Trace`

Connect the model that feeds the guider. Optionally connect:

- `source_video_latent`: the source video encoded by the H3 video VAE, used only as the preservation baseline;
- `target_av_latent`: the exact joint AV latent sent to the sampler, used only to record stream and noise-mask metadata.

The node writes one directory per sample under:

`ComfyUI/output/h3_lipsync_lab/`

Artifacts:

- `manifest.json`
- `block_metrics.csv`
- `attention_metrics.csv`
- `step_metrics.csv`
- `frame_metrics.csv`
- `summary.json`
- `report.md`

Default capture is deliberately bounded: early/middle/late blocks and early/middle/late sampling steps, conditional branch only. Use `all` only for a deliberate diagnostic run.

Cross-stream attention capture is experimental and disabled by default. ComfyUI's optimized-attention override path can bypass H3's preferred attention dispatch, so it is not part of the strict output-neutral baseline. If explicitly enabled, it measures bounded target-audio/target-video query attention mass by packed key category. If another attention override is already present, capture is disabled rather than replacing it; block and source-drift metrics still run.

## Integration order

Place the trace after model/sampler patches and immediately before the guider. Existing H3 `dit/double_block` replacements found at execution time are chained and measured; they are not discarded.

The coupling node exposes two independent routing controls. `audio_routing` is
`global`, `window`, or `nearest` over native packed target-audio rows.
`reference_routing` is `ref_img` for Ref2VA moving references,
`cond_endpoint` for a separately named native FL2VA endpoint-subtraction
hypothesis, or `none`. The default `ref_img` behavior preserves existing
Ref2VA graphs. Native FL2VA has no `ref_img` segment, so endpoint subtraction
must never be described as moving-reference subtraction.

For T8's dual-clock graph, route `MiniMaxH3DualClockSamplerT8`'s patched model output through the trace and then into `BasicGuider`. Keep its sampler and sigma outputs connected directly to `SamplerCustomAdvanced`.

For Exact Audio Lock, route the loaded Ref2VA model through the trace and then into `BasicGuider`. The audio-lock latent still connects directly to `SamplerCustomAdvanced`.

## Validation

CPU-only core tests:

```bash
python -m pytest -q tests
```

The tests cover selection parsing, packed-segment aggregation, source-latent drift math, and bounded artifact writing. GPU/H3 inference parity remains a separate validation gate.

The repository's initial publication was syntax-checked and its example API graphs were structurally validated. Tensor tests were not executed on the authoring host because that host's default Python environment did not include PyTorch or pytest.

## Boundaries

- no model-conditioning masking, inpainting, donor frames, or ControlNet;
- the optional `LipForcingNotebookPostprocess` node performs only post-decode
  pixel compositing and pinned `AlignRestore` paste-back; it does not alter H3
  conditioning or claim better phoneme timing;
- no checkpoint or sampler changes;
- no full activation dumps;
- no edits to ComfyUI or third-party custom nodes;
- high residual energy is correlation, not proof of a lip-sync-specific block.
