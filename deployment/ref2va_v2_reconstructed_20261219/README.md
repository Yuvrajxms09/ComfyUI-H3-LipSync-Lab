# Ref2VA V2 reconstructed runtime snapshot

This directory is an archival snapshot of the isolated runtime that reproduced
the Dec 16-quality RDJ + Discord output on 2026-12-19.

Contents:

- `comfyui.py` — exact reconstructed Modal app source used for the isolated
  deployment;
- `runtime/model.py` — pinned H3 model source;
- `runtime/nodes_minimax_h3.py` — pinned stock H3 ComfyUI node source;
- `runtime/nodes.py` — pinned Lab coupling/trace source before the deployment's
  Score Bias hook insertion;
- `runtime/trace_core.py` — pinned trace source;
- `runtime/score_bias_multi_arm.py` — Score Bias implementation;
- `reconstruction_manifest.json` — source and SHA-256 provenance;
- `dec16_graph_reference.json` — exact submitted Dec 16-style graph used for
  the completed reproduction.

This snapshot is intentionally separate from the current V5 app. Deploying it
requires the same surrounding Modal workspace assets used by the successful
reconstruction, including the pinned LipForcing and ExactAudioLock assets and
the existing Ref2VA volume. It must not be imported automatically by the V5
production deployment.

The completed proof run is documented in:

```text
docs/REF2VA_V2_RECONSTRUCTED_20261219.md
```

