# Scripts

## Current direct-deployment lane

1. Install ComfyUI `v0.39.0` and clone this Lab repository under
   `ComfyUI/custom_nodes/ComfyUI-H3-LipSync-Lab`.
2. Install the pinned custom nodes and apply the Exact Audio Lock mask-layout
   patch described in the root README.
3. Run `install_ref2va_v5_runtime.sh /path/to/ComfyUI`.
4. Run `install_ref2va_score_bias2_hook.sh /path/to/ComfyUI`.
5. Start ComfyUI with `H3_SCORE_BIAS_ACTIVE=1` and verify the live schema.
6. Run `prod_script.py` with `examples/prod_1.json`.

The installer is the required runtime step. It copies the pinned V5 H3 model
and node overlay, applies the explicit no-MLP patch, and refuses the wrong
ComfyUI version. The Score Bias installer adds the fixed native attention hook;
the workflow JSON cannot enable that hook by itself.

## Client

`prod_script.py` stages source video and audio, submits the six-step workflow,
waits for completed history, downloads the generated video, muxes the original
input audio into the final MP4, and writes the preflight, graph, history,
descriptors, and manifest.

The older 25-step runners remain available for regression control only. They
are not the selected speed/quality lane.
