# Production inference clients

These are the only inference entrypoints in this handoff package.

## Selected ordinary-output lane

Use:

~~~
run_ref2va_persistent_score_bias_melband_alignrestore.py
~~~

This loads the canonical MelBand + Ref2VA workflow, stages the source video
and original input audio, applies the native 24-FPS H3 duration grid, submits
Score Bias 2 with bias 2.0 and time scale 8.0, waits for completed history, and
downloads the result. The workflow itself contains
`LipForcingNotebookPostprocess`; the runner does not insert or rewrite graph
nodes. It muxes the original input audio into the delivered MP4 after
inference.

## Baseline control

Use:

~~~
run_ref2va_persistent_lipforcing_alignrestore.py
~~~

This uses the same graph and postprocessor with score_bias_enabled=false.
Use it for a regression control or an A/B comparison.

## Duration

~~~
h3_duration_contract.py
~~~

The production client accepts a user-facing duration, pads internally to the
smallest H3 `17k+5` frame grid, and trims/remuxes the final output back to the
requested native 24-FPS duration. If duration is omitted, the input-audio
duration is used. Every completed run writes a manifest with the workflow
hash, duration plan, conditioning-audio path, original final-audio path, and
completed prompt ID.

The input audio has two explicit roles:

1. MelBand vocals condition H3 inside the workflow.
2. The original uploaded audio is muxed into the final delivered video.

No time-stretching or looping is performed; only duration-bound trimming or
trailing-silence padding is allowed.

Do not use historical scripts from the archive as production entrypoints.
