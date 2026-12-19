# Reference deployment assets

The dev team is not required to use Modal. This directory contains only the
small pieces needed to reproduce the validated reference environment or to
understand how its assets were staged.

## Volume bootstrap

~~~
populate_ref2va_volume.py
~~~

The script stages the official Ref2VA checkpoint, Qwen text encoder, FP16 video
VAE, FP32 audio VAE, MelBand RoFormer weight, fixed LipForcing mask, and the
required InsightFace detectors. It writes SHA-256 values to
h3_ref2va_model_manifest.json.

It expects an authenticated Modal secret named huggingface-secret when the
selected model files require it. Credentials are never stored in this repo.

## Score Bias implementation

~~~
score_bias.py
~~~

This is the fixed Score Bias 2 attention hook used by the selected worker. It
is committed in the Lab custom-node package and called directly from the H3
attention seam in `nodes.py`. It is not a ComfyUI graph node. For direct
ComfyUI deployment from this repository, run:

~~~bash
./scripts/install_ref2va_score_bias2_hook.sh /path/to/ComfyUI
H3_SCORE_BIAS_ACTIVE=1 python main.py
~~~

The installer copies the committed `score_bias.py` into the installed Lab
checkout and verifies that the committed `nodes.py` contains the matching
import and call. No runtime source patch is required. The production values
are bias 2.0 and time scale 8.0.

## Image versus application boundary

The Modal image installs runtime dependencies and custom nodes. The production
inference client owns input staging, duration-grid padding, graph patching,
history recovery, output download, original-audio muxing, and manifest
creation. A different production platform can reuse the same graph, nodes,
hook, model manifest, and client contract without using Modal.
