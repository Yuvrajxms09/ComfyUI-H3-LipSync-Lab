# V2/V5 ComfyUI and H3 MLP version audit

Date: 2026-12-19

This audit records only source and completed-run evidence. It separates the
ComfyUI version reported by the server from the `model.py` source copied into
the image.

## Completed-run version evidence

The live `/system_stats` response saved in each run reports:

| Run | Reported ComfyUI | PyTorch |
| --- | --- | --- |
| `runs/ref2va_rdj_discord_1248x704_score_bias2_v2_reconstructed_20261219/` | `0.39.0` | `2.10.0+cu130` |
| `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_raw_audio_no_mux_20261219/` | `0.39.0` | `2.10.0+cu130` |
| `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219_retry1/` | `0.39.0` | `2.10.0+cu130` |

So V2 and V5 did not use different reported ComfyUI versions. Both reported
`0.39.0`.

## V2 model source

`modal-comfyui/comfyui_isolation_full_v2.py` copies
`modal-comfyui/v2_matrix_sources/model.py` into the runtime image as
`comfy/ldm/minimax/model.py`.

The V2 `DiTBlock.forward` implementation ends with:

```python
h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
```

The V2 source has no `MLP_CHUNK_TOKENS` symbol and no `tensor_split(2)` call.

## V5 model source and patch

`modal-comfyui/comfyui_isolation_model_only.py` copies the local
`ComfyUI/comfy/ldm/minimax/model.py` into the image, then runs
`modal-comfyui/patch_disable_h3_mlp_chunk.py`.

The local source copied by V5 is ComfyUI `0.48.0` at commit
`459abce5d0960d7ec4b64b1afbf2fc7268472cff`. That source contains:

```python
if h.shape[0] <= MLP_CHUNK_TOKENS:
    return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
for hs in h.tensor_split(2):
    hs.copy_(self.mlp(hs))
return _mod_gate(x, gate_mlp, h, mod_segments)
```

The chunking change is commit
`fb589eb5111a5d119e367ccc670f4c08455227d9`. A direct inspection of stock
ComfyUI tag `v0.39.0` shows that tag has the earlier full-sequence
`self.mlp(h)` implementation and does not contain either chunking symbol.

The V5 image-time patch replaces the entire branch with:

```python
return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
```

## Final determination

- V2 reported `0.39.0` and its effective model source did not contain
  `tensor_split(2)`.
- V5 reported `0.39.0`, but its copied base `model.py` came from the newer
  local source and did contain `tensor_split(2)` before the image patch.
- The V5 image build then removed that branch before ComfyUI startup.
- The Pika workflow JSON does not control this behavior; the no-MLP result
  comes from the V5 image-time code patch.

The completed run artifacts record the version and the V5 manifest records the
image-time no-MLP patch, but they do not contain a post-startup SHA-256 dump of
the runtime's `model.py`. The source/build provenance above is therefore the
verified implementation record; a future deployment smoke test should also
save the runtime file hash if cryptographic runtime proof is required.
