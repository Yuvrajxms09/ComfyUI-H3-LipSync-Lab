# Ref2VA selected output lane: Score Bias 2 + AlignRestore — 2026-12-17

## Decision

The operator selected fixed Score Bias 2 plus the notebook-parity post-decode
mouth composite and pinned `AlignRestore` for ordinary Ref2VA output. The
dense native baseline plus the same postprocessor remains a diagnostic control
and regression lane only; it is not a production fallback. The stronger
quality lock, including the matched fresh RDJ + Discord comparison, is in
[`REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md`](REF2VA_SCORE_BIAS_PRODUCTION_QUALITY_LOCK_2026-12-22.md).

As of 2026-12-18, the ordinary production graph also includes MelBand
RoFormer. MelBand vocals condition H3, while the production runner muxes the
original uploaded audio back into the delivered MP4. The current entrypoints
are documented in
`REF2VA_MELBAND_SCORE_BIAS_ALIGNRESTORE_PRODUCTION_20261218.md`.

The reason is visual quality, not a claimed universal timing fix: Score Bias 2
produces stronger and more useful lip/jaw movement on difficult edge cases,
while baseline and Score Bias are generally neck-and-neck on easier videos.
The operator's RDJ Discord/Despacito review judged Score Bias 2 materially more
useful; the weak baseline comparison showed little or no visible lip movement.
The postprocessor is credited with source-pixel preservation and boundary
cleanup. The movement advantage is attributed to Score Bias 2, not to
`AlignRestore`.

This decision does not rescue the known Jude + cleaned/unclean Rap God case.
Both arms remain very bad there. The evidence-level diagnosis remains
source-audio-context interaction, not a confirmed microscopic tensor cause.

## Fixed configuration

The selected production runner is:

```text
../scripts/run_ref2va_persistent_score_bias_melband_alignrestore.py
```

The selected production workflow is:

```text
../examples/ref2va_production_score_bias_melband_alignrestore_vhs_graph_template_api.json
```

It runs on the persistent Score Bias worker:

```text
app:       modal-comfyui-h3-ref2va-score-bias
endpoint:  https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run
bias:      2.0
time_scale: 8.0
post:      LipForcingNotebookPostprocess
```

The rest of the graph is held at the accepted native Ref2VA contract:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- VHS direct-load with 32-aligned output;
- fixed LipForcing mask and exact external-audio lock;
- 25 steps, `res_multistep`, simple scheduler, denoise `1.0`, seed `424242`;
- audio/reference coupling `.05/.15`, blocks `25..49`;
- normalized residuals, energy gate enabled, reference subtraction `0..100`;
- no LoRA or acceleration adapter.

The baseline control uses the persistent baseline worker and
`../scripts/run_ref2va_persistent_lipforcing_alignrestore.py`. It keeps every
setting above but proves `score_bias_enabled=false` in its manifest.

## Postprocessing semantics

The postprocessor is not a new H3 conditioning path. After H3 VAE decode it:

1. aligns the source and decoded full-frame images using the pinned
   LipForcing geometry;
2. composites generated mouth pixels with original aligned pixels outside the
   editable mouth region;
3. resizes to the native AlignRestore crop geometry; and
4. calls the pinned `AlignRestore.restore_img()` inverse warp, erosion,
   Gaussian-blur, and soft alpha paste-back.

This is algorithmically equivalent to the notebook's post-decode restoration
path. It does not port LipForcing's trained masked-video conditioning into H3,
and it cannot create missing phoneme timing. Score Bias changes H3 attention;
AlignRestore controls the decoded pixel boundary and source preservation.

## Audio roles

The submitted production graph has two audio consumers from the same upload:

```text
raw uploaded audio ─────────────────────────────→ MiniMaxH3AddGuide
                                                   → cond_audio / guide conditioning

raw uploaded audio -> MelBandRoFormer vocals -> MiniMaxH3TimedAudio
                   -> MiniMaxH3ExactAudioLock -> target AV-latent audio path
```

The `frame_idx` from `MiniMaxH3TimedAudio` is also connected to AddGuide, so
the timeline anchor is shared even though AddGuide receives the raw waveform
and ExactAudioLock receives the MelBand vocal output. This split is part of the
submitted graph and has not been causally isolated.

The runner then muxes the raw uploaded audio into the final MP4. The MelBand
vocal stem is not the delivered soundtrack, is not time-stretched, and is not
looped. The runner applies the native 24-FPS duration contract before staging
and trims or tail-pads only as required by the requested duration.

## Evidence and provenance

The complete selected batch is:

```text
runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/
```

It contains 17/17 completed cases across two persistent Score Bias workers.
Every completed manifest proves `score_bias_enabled=true`, bias `2.0`, time
scale `8.0`, and `postprocess_node=LipForcingNotebookPostprocess`. The
sequential scheduler state, per-case logs, prompt responses, completed
histories, output descriptors, manifests, and MP4s are the source of truth.

The matched baseline control batch is:

```text
runs/ref2va_rdj_baseline_alignrestore_sequential_20261217/
```

It contains 3/3 completed RDJ cases with
`score_bias_enabled=false` and the same postprocessor.

Important selected outputs include:

| Case | Output |
| --- | --- |
| Jude + cleaned Rap God | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app1/jude_rapgod_clean/output/persistent_score_bias_notebook_alignrestore_01.mp4` |
| RDJ 704-class + cleaned Rap God | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app1/rdj_704_rapgod_clean/output/persistent_score_bias_notebook_alignrestore_01.mp4` |
| RDJ 704-class + cleaned Despacito | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app1/rdj_704_despacito_clean/output/persistent_score_bias_notebook_alignrestore_01.mp4` |
| RDJ 1080-class + cleaned Rap God | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app1/rdj_1080_rapgod_clean/output/persistent_score_bias_notebook_alignrestore_01.mp4` |
| RDJ 1080-class + cleaned Despacito | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app1/rdj_1080_despacito_clean/output/persistent_score_bias_notebook_alignrestore_01.mp4` |
| Mean Women Tiptoe + Discord/Rap God | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app2/mean_women_tiptoe_discord/` and `app2/mean_women_tiptoe_rapgod_clean/` |
| What Makes People Attractive + Discord/Rap God | `runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/app2/what_makes_people_attractive_discord/` and `app2/what_makes_people_attractive_rapgod_clean/` |

The exact RDJ 704-class + Discord combination was not part of the 17-case
Score Bias 2 + AlignRestore batch. A previous Score Bias 2-only RDJ Discord
output exists, but it has no `LipForcingNotebookPostprocess` node and must not
be labelled as a combined output.

Some cleaned Rap God outputs are 3.75 seconds although approximately 4.04
seconds were staged. Each affected manifest records the missing tail; do not
claim the absent final segment was tested.

## Agent execution rule

For a routine output, use the selected persistent Score Bias 2 + MelBand +
AlignRestore runner and fixed values above. For a baseline control or
regression A/B, use
the separate persistent baseline AlignRestore runner. Never use the retired
one-shot score-bias controller, `--detach`, a temporary worker, an unrecorded
graph, or a bias/time-scale sweep. Require completed history, downloaded MP4,
and manifest proof before calling a case complete. The production runner
intentionally does not perform live schema/object-info validation; the
checked-in workflow is the source of truth.

The production runner must never substitute the baseline runner when Score
Bias OOMs; a baseline artifact is diagnostic-only and cannot be delivered as
ordinary output. See the quality lock linked above.

## FPS decision — 2026-12-18

The selected lane remains native 24 FPS. A true internal 30-FPS RDJ + cleaned
Rap God run with the same Score Bias 2 and AlignRestore stages produced visible
mouth/articulation artifacts in the short output and was rejected as unusable.
30 FPS is therefore not an alternative selected lane and must not be scheduled
for ordinary output. See
`REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md` for the exact run,
measured metadata, and rejection evidence.
