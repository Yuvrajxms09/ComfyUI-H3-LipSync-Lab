# V5 H3 overlay for ComfyUI 0.39.0

This directory contains the exact two H3 source files used by the validated V5
worker build. It is an overlay, not a complete ComfyUI checkout.

Source provenance:

- source checkout: local `ComfyUI`
- source commit: `459abce5d0960d7ec4b64b1afbf2fc7268472cff`
- source version: `0.48.0`
- files are pinned by `SHA256SUMS`

The tested deployment installs ComfyUI `v0.39.0` as the package/runtime base,
then copies these two files into that checkout. The overlay contains the H3
row-mask metadata seam required by the LipSync Lab coupling and the current H3
node/model compatibility changes. Its model file also contains the later MLP
chunking branch, so the installer applies
`patches/minimax_h3_disable_mlp_chunking.patch` after copying the overlay.

Do not copy the entire local `ComfyUI` checkout and do not use `latest` for
this lane. Run `scripts/install_ref2va_v5_runtime.sh` from the Lab repository
against the installed `v0.39.0` checkout.
