# Production inference clients

These are the only inference entrypoints in this handoff package.

## Selected ordinary-output lane

Use:

~~~
run_ref2va_persistent_score_bias_lipforcing_alignrestore.py
~~~

This submits the native Ref2VA graph, uses Score Bias 2 with bias 2.0 and
time scale 8.0, and inserts LipForcingNotebookPostprocess before final video
creation. It requires a persistent ComfyUI API endpoint exposing the required
nodes.

## Baseline control

Use:

~~~
run_ref2va_persistent_lipforcing_alignrestore.py
~~~

This uses the same graph and postprocessor with score_bias_enabled=false.
Use it for a regression control or an A/B comparison.

## Shared baseline transport

The two clients share media staging and graph validation from:

~~~
run_ref2va_persistent_baseline.py
~~~

It is a helper and a separately callable dense baseline client. It refuses to
submit a graph containing a score-bias node.

## Duration

~~~
h3_duration_contract.py
~~~

The clients accept a user-facing duration, pad internally to the smallest H3
17k+5 frame grid, and trim/remux the final output back to the requested native
24-FPS duration. Every completed run writes a manifest and validates the final
frame count.

Do not use historical scripts from the archive as production entrypoints.
