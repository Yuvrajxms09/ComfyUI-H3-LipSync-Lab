# Ref2VA MelBand + Score Bias 2 production lane — 2026-12-18

## Decision

The selected production workflow now includes MelBand RoFormer directly in the
API graph.

MelBand is used to improve the audio signal supplied to H3 for lip
conditioning. It does **not** replace the user's soundtrack. The production
runner always muxes the original uploaded audio into the delivered MP4 after
ComfyUI inference.

This replaces the earlier standalone-MelBand-only operating rule. The older
standalone comparisons remain useful historical evidence for why the
conditioning path was selected.

## Canonical files

- Workflow:
  `examples/ref2va_production_score_bias_melband_alignrestore_vhs_graph_template_api.json`
- Runner:
  `scripts/run_ref2va_persistent_score_bias_melband_alignrestore.py`
- Duration contract:
  `scripts/h3_duration_contract.py`
- Postprocessor:
  `lipforcing_postprocess.py`

The previous non-MelBand Score Bias + AlignRestore workflow and runner remain
in the repository for provenance, but they are not the ordinary production
entrypoints.

## Graph audio contract

The canonical submitted graph has two audio paths from the same uploaded WAV:

```text
LoadAudio(raw upload) ────────────────────────────→ MiniMaxH3AddGuide
                                                    → cond_audio / positive guide conditioning

LoadAudio(raw upload) → MelBandRoFormerSampler
                         output 0: vocals
                       → MiniMaxH3TimedAudio
                       → MiniMaxH3ExactAudioLock
                          → target AV latent audio path
                          → final CreateVideo audio output
```

`MiniMaxH3AddGuide` receives the raw uploaded audio as its `audio` input and
receives the `frame_idx` output from `MiniMaxH3TimedAudio`. Thus the timeline
anchor is shared, but the guide-audio payload and the locked AV-latent audio
payload are not the same signal: the guide sees raw audio, while the lock sees
the MelBand vocal output. This is the actual submitted-graph contract and must
not be collapsed into a single linear raw-audio-to-MelBand description.

The runner then packages the final result as:

```text
generated video frames + original uploaded audio -> delivered MP4
```

The final soundtrack is therefore the original uncleaned input audio at the
user's original speed. MelBand vocals are never used as the delivered
soundtrack. The runner does not time-stretch, loop, or replace the original
audio; it only trims to the requested duration or pads the tail with silence
when the duration contract requires it. The raw-guide versus MelBand-lock split
is an unisolated diagnostic variable, not a proven cause of any failure.

## Fixed generation contract

- official Ref2VA checkpoint:
  `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- MelBand:
  `MelBandRoformer_fp16.safetensors`;
- dense/default attention;
- fixed LipForcing mask;
- notebook-parity `LipForcingNotebookPostprocess` and AlignRestore;
- 25 steps, `res_multistep`, simple scheduler, denoise 1.0;
- seed 424242;
- native 24 FPS;
- audio/reference coupling 0.05/0.15, blocks 25..49;
- energy gate enabled, reference subtraction steps 0..100;
- Score Bias 2 with bias 2.0 and time scale 8.0;
- no LoRA or acceleration adapter.

The runner uses the duration contract for every request. A requested duration
is rounded to native 24-FPS frames, padded internally to the smallest H3
`17k+5` frame grid, then trimmed back to the requested frame count during
final packaging.

## Runtime assets

The MelBand model is stored in the existing Modal Volume:

```text
hf-hub-cache-ref2va-lipsync
ComfyUI/models/diffusion_models/MelBandRoformer_fp16.safetensors
```

Source: `Kijai/MelBandRoFormer_comfy`  
SHA-256:
`6119aef379a6c7264e0b37db65ae1e6488b8ca4a00baf56d6d244737b8488226`

The image must also install
[`ComfyUI-MelBandRoFormer`](https://github.com/kijai/ComfyUI-MelBandRoFormer)
alongside the existing H3, VideoHelperSuite, Exact Audio Lock, LipForcingMask,
and LipSync Lab nodes.

## Runner behavior

The production runner deliberately does not perform live schema/object-info
validation. The canonical workflow is the source of truth. It:

1. loads the checked-in API workflow;
2. stages the source video and original audio;
3. applies the native 24-FPS duration/frame-grid contract;
4. patches only runtime media, dimensions, frame count, duration, and output
   prefix;
5. uploads the staged media and submits the graph to the persistent Score Bias
   2 endpoint;
6. waits for completed history and downloads the ComfyUI output;
7. muxes the original uploaded audio into the final MP4;
8. writes the workflow hash, prompt ID, duration plan, audio roles, output
   metadata, and final paths to `run_manifest.json`.

## Verification status

The Modal Volume and live worker were verified after deployment:

- the Volume contains the MelBand checkpoint;
- `MelBandRoFormerModelLoader` exposes
  `MelBandRoformer_fp16.safetensors`;
- `MelBandRoFormerSampler` exposes vocals and instruments outputs;
- the canonical graph contains the complete route above.

The first inline MelBand graph verification completed on Leo at 576x576 with
Score Bias 2 and AlignRestore. Its raw generated output used MelBand-derived
audio internally, and the output audio differed from the staged input audio.

The production runner was then verified end-to-end with Leo plus the original
unclean Rap God WAV:

```text
runs/ref2va_production_melband_runner_leo_unclean_rapgod_20261218/
```

The requested 3.75-second contract produced exactly 90 frames at 24 FPS. The
final MP4 contains the original audio: after decoding both streams to mono
PCM16/32 kHz, the final soundtrack correlated at 0.99927 with the original
input, while it correlated at only 0.87447 with the raw ComfyUI output audio.
This verifies that MelBand conditioning and original-audio delivery are
separate paths.

## Operational boundary

This lane is the ordinary production path. Do not silently substitute the
older raw-audio workflow, baseline worker, 30-FPS lane, LoRA, adapter, or a
different MelBand output. If the original-audio mux step fails its frame-count
contract, treat the run as failed instead of delivering a video with an
unknown duration.
