# Ref2VA Pika Flex six-step + no-MLP production lane

Date: 2026-12-19

## Production decision

The selected production lane is now:

```text
current V5 H3 runtime
explicit no-MLP-chunk runtime patch
official Ref2VA checkpoint
FP16 video VAE + FP32 audio VAE
dense/default attention
Pika H3 Flex Ref2VA LoRA, strength 1.0
LCM sampler
six sampling intervals with the validated manual sigma schedule
Score Bias 2.0, time scale 8.0
coupling audio .05, reference .15, blocks 25..49
normalized residuals, energy gate enabled, reference steps 0..100
fixed LipForcing mask, zero mask growth
exact supplied audio lock
raw audio path, no MelBand conditioning node
no notebook AlignRestore/postprocess node
no post-inference audio mux
native 24 FPS
seed 424242
```

The 25-step no-MLP/no-LoRA lane remains the regression control. It is not the
selected speed/quality production lane.

## Verified ComfyUI version and MLP provenance

Both the V2 and V5 run artifacts report ComfyUI `0.39.0` in their live
`persistent_preflight.json` `/system_stats` response. The version number alone
does not describe the effective H3 model source in these images.

Stock ComfyUI tag `v0.39.0` does **not** contain MLP chunking. The chunking
change was introduced later by commit
`fb589eb5111a5d119e367ccc670f4c08455227d9` (`Reduce MiniMax-H3 peak VRAM
(MLP chunking)`, #18298):

```python
if h.shape[0] <= MLP_CHUNK_TOKENS:
    return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
for hs in h.tensor_split(2):
    hs.copy_(self.mlp(hs))
return _mod_gate(x, gate_mlp, h, mod_segments)
```

The two runtimes differed in how they supplied `model.py`:

| Runtime | Reported ComfyUI version | Effective H3 model source | `tensor_split(2)` |
| --- | --- | --- | --- |
| V2 | `0.39.0` | `modal-comfyui/v2_matrix_sources/model.py`, copied by `comfyui_isolation_full_v2.py` | No; its `DiTBlock.forward` directly calls `self.mlp(h)` |
| V5 before image patch | `0.39.0` | The local newer `ComfyUI/comfy/ldm/minimax/model.py` copied by `comfyui_isolation_model_only.py` | Yes; the source contains `MLP_CHUNK_TOKENS` and `tensor_split(2)` |
| V5 after image patch | `0.39.0` | The same copied file after `patch_disable_h3_mlp_chunk.py` runs | No; the patch replaces the branch with `self.mlp(h)` |

Therefore, the precise answer is: V2 and V5 used the same reported ComfyUI
version, but V5's copied base source contained the later chunking change and
the V5 image build removed it before startup. V2 never had that branch in its
effective model source.

The production fix is an explicit source patch that always executes
`self.mlp(h)` for the packed sequence. ComfyUI version and MLP-chunk behavior
are separate controls. Apply
`patches/minimax_h3_disable_mlp_chunking.patch` to the image's
`comfy/ldm/minimax/model.py` before starting the worker.

The patch is code-level, not a JSON workflow option. The workflow only carries
the Pika LoRA and six-step sampler selection.

## Canonical artifacts

- Workflow: `examples/ref2va_production_pika_flex6_no_mlp_vhs_graph_template_api.json`
- Runner: `scripts/run_ref2va_persistent_pika_flex6_no_mlp.py`
- Direct install guide: `docs/REF2VA_V5_NON_MODAL_INSTALL_2026-12-19.md`
- V5 H3 overlay: `runtime/v5_h3_overlay/`
- Runtime installer: `scripts/install_ref2va_v5_runtime.sh`
- Score Bias installer: `scripts/install_ref2va_score_bias2_hook.sh`
- Runtime patch: `patches/minimax_h3_disable_mlp_chunking.patch`
- Score Bias implementation: `score_bias.py`, called from the committed Lab `nodes.py`
- Exact Audio Lock patch: `patches/ComfyUI-H3-ExactAudioLock-h3-mask-layout.patch`
- 25-step regression workflow: `examples/ref2va_production_vhs_graph_template_api.json`
- 25-step regression runner: `scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py`

The canonical Pika workflow has these intentional properties:

- `LoraLoaderModelOnly` loads
  `pika_h3_flex_ref2va_comfy_bf16.safetensors` at strength `1.0`;
- node `123` selects `lcm`;
- node `124` uses manual sigmas
  `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0`;
- the coupling node receives the LoRA-modified model;
- trace indices are `0,2,5`, valid for six sampling intervals;
- the graph has no `MelBandRoFormerSampler` and no
  `LipForcingNotebookPostprocess` node;
- `MiniMaxH3ExactAudioLock` supplies the delivered audio through
  `CreateVideo`, so the runner does not perform a second audio mux.

## Completed evidence for the lane

The operator reviewed the recovered no-MLP output as good and equivalent to
the V2 result. The following target renders completed with the exact canonical
runtime/graph family:

- RDJ + Discord, 1248x704: `runs/ref2va_rdj_discord_1248x704_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219_retry1/`
- Hemsworth + Discord, 448x864: `runs/ref2va_hemsworth_448x864_discord_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/`
- Hemsworth + Rap God, 448x864: `runs/ref2va_hemsworth_448x864_rapgod_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/`
- RDJ + Rap God, 1248x704: `runs/ref2va_rdj_1248x704_rapgod_score_bias2_v5_no_mlp_chunk_pika_flex6_raw_audio_no_mux_20261219/`

Each completed history reports `status_str: success` and `completed: true`.
The retained controls are the matching 25-step no-MLP/no-LoRA runs beside the
Pika roots. The media contracts are native 24 FPS with exact audio-lock
streams and frame-aligned output durations.

## Deployment requirement

A production deployment is not valid if it merely loads this JSON. The direct
runtime must also install the native Score Bias hook and launch with
`H3_SCORE_BIAS_ACTIVE=1`. The runtime must prove all of the following before
accepting traffic:

1. ComfyUI `v0.39.0` is installed and the pinned V5 H3 overlay is applied;
2. the no-MLP patch is applied to the overlaid `model.py`;
3. the checked-out Lab `nodes.py` imports and applies its committed `score_bias.py`;
4. live `/system_stats` reports the intended ComfyUI/Torch runtime;
5. live `/object_info/LoraLoaderModelOnly` exposes
   `pika_h3_flex_ref2va_comfy_bf16.safetensors`;
6. live `/object_info` exposes every node in the canonical graph;
7. a completed smoke render has `history.status.completed == true`;
8. the downloaded MP4 has the requested resolution, native 24 FPS, frame
   count, duration, and exact audio stream.

The no-MLP patch must be applied in the direct ComfyUI runtime build or image
build before ComfyUI starts. Editing only the workflow JSON cannot activate
it. The non-Modal installation procedure is documented in
`docs/REF2VA_V5_NON_MODAL_INSTALL_2026-12-19.md`.

## Regression boundary

The dense 25-step no-MLP/no-LoRA graph remains the regression control. If a
future change modifies the checkpoint, VAE, attention backend, mask geometry,
coupling values, source/audio contract, or final audio path, it is a new A/B;
it is not this production lane. CodecOPSD and all rejected non-Pika LoRAs stay
out of scope.
