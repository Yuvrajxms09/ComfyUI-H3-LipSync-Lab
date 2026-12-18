# Reference deployment assets

The dev team is not required to use Modal. This directory contains only the
small pieces needed to reproduce the validated reference environment or to
understand how its assets were staged.

## Volume bootstrap

~~~
populate_ref2va_volume.py
~~~

The script stages the official Ref2VA checkpoint, Qwen text encoder, FP16 video
VAE, FP32 audio VAE, fixed LipForcing mask, and the required InsightFace
detectors. It writes SHA-256 values to h3_ref2va_model_manifest.json.

The production workflow also requires
`diffusion_models/MelBandRoformer_fp16.safetensors` from
`Kijai/MelBandRoFormer_comfy`. In the current Modal deployment it is populated
by `modal-comfyui/scripts/populate_melband_volume.py` into the same
`hf-hub-cache-ref2va-lipsync` Volume.

It expects an authenticated Modal secret named huggingface-secret when the
selected model files require it. Credentials are never stored in this repo.

## Score Bias implementation

~~~
score_bias_multi_arm.py
~~~

This is the fixed Score Bias 2 attention hook used by the selected worker. It
is not a ComfyUI graph node and must be installed by the runtime integration
that owns the H3 attention hook. The production values are bias 2.0 and time
scale 8.0.

## Image versus application boundary

The Modal image installs runtime dependencies and custom nodes. The production
inference client owns input staging, duration-grid padding, graph patching,
history recovery, output download, original-audio muxing, and manifest
creation. A different production platform can reuse the same graph, nodes,
hook, model manifest, and client contract without using Modal.
