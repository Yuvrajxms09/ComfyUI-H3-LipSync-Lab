# Ref2VA V2 reconstruction and audio-path audit — 2026-12-19

## Status

This branch preserves the isolated V2-style runtime that reproduced the strong
Dec 16 RDJ + Discord result. It is an archival and regression-control branch;
it does not replace or modify the current V5 production app.

- Branch: `codex/ref2va-v2-reconstructed-20261219`
- Repository: `Yuvrajxms09/ComfyUI-H3-LipSync-Lab`
- Reconstructed Modal app: `modal-comfyui-h3-ref2va-v2r-20261219`
- Production app left untouched: `modal-comfyui-h3-ref2va-score-bias`, version 5
- V2 source snapshot: `deployment/ref2va_v2_reconstructed_20261219/`

The snapshot contains the deployed `comfyui.py`, the H3 model/node sources,
the LipSync Lab coupling and trace sources, the Score Bias implementation, the
reconstruction manifest, and the exact Dec 16 graph reference used for the
reproduction. No model weights or media are committed.

## Reproduction evidence

The V2 reconstruction completed the 720-class RDJ + Discord run with:

- source contract: 1920x1080 source, rendered to 1248x704;
- native 24 FPS, 107 frames, 4.458333 seconds;
- official Ref2VA checkpoint;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- 25 steps, `res_multistep` / simple scheduler, denoise `1.0`;
- seed `424242`;
- fixed zero-growth LipForcing mask;
- audio/reference coupling `.05/.15`, blocks `25..49`;
- energy gate enabled;
- Score Bias `2.0`, time scale `8.0`;
- no MelBand branch;
- no AlignRestore postprocess;
- prompt: `b8f4f6eb-1d85-4d74-b0fb-425804ee9757`.

Output archive:

```text
runs/ref2va_rdj_discord_1248x704_score_bias2_v2_reconstructed_20261219/
```

Output file:

```text
runs/ref2va_rdj_discord_1248x704_score_bias2_v2_reconstructed_20261219/output/persistent_score_bias_01.mp4
```

The output completed successfully and probes as 1248x704, 24 FPS, 107 video
frames, and 4.458333 seconds. The source staging step explicitly removed source
video audio with FFmpeg `-an`.

## V2 versus V5 audio paths

### V2 reconstruction

```text
supplied Discord WAV
  -> LoadAudio
  -> MiniMaxH3TimedAudio
  -> MiniMaxH3ExactAudioLock
       -> H3 target AV-latent audio path
       -> CreateVideo audio input
  -> SaveVideo
```

The V2 runner downloads the ComfyUI `SaveVideo` result. It does not run a
post-inference audio mux. The same supplied raw Discord WAV therefore drives
conditioning, exact audio lock, and the delivered soundtrack, subject only to
the final MP4 encoder's AAC encoding.

### Current V5 production lane

The V5 runner is explicitly different:

```text
raw uploaded audio -> MiniMaxH3AddGuide
raw uploaded audio -> MelBand vocals -> MiniMaxH3TimedAudio
                         -> MiniMaxH3ExactAudioLock
generated ComfyUI video -> ffmpeg mux with original uploaded audio -> MP4
```

`scripts/run_ref2va_persistent_score_bias_melband_alignrestore.py` contains
the `mux_original_audio()` step. It maps the generated video stream from input
0 and the original uploaded audio stream from input 1 after ComfyUI has
finished. The final soundtrack is intentionally the original upload, not the
MelBand vocal stem.

## Can the final source-audio mux explain the V5 quality loss?

Not by itself. The final mux occurs after H3 denoising and after the video
frames already exist, so it cannot change the rendered mouth pixels. It can
change the delivered soundtrack, but not the causal video generation that
produced those pixels.

There is, however, a related V5 difference that can affect lipsync: V5 sends
MelBand vocals into `MiniMaxH3ExactAudioLock` while sending raw audio to
`MiniMaxH3AddGuide`, then delivers the raw audio after inference. V2 uses one
raw audio signal for all three roles. That raw-versus-MelBand conditioning
split is a plausible source of different mouth behavior; it is not the same
thing as the final mux step, and it has not yet been isolated as the root
cause.

Other material differences are also present in the V5 lane:

- `LipForcingNotebookPostprocess` / AlignRestore runs after decoding;
- the V5 graph contains the MelBand conditioning branch;
- the V5 worker loads a different runtime source arrangement than this V2
  reconstruction.

The evidence therefore supports this conclusion:

> The final original-audio mux is not a credible explanation for worse mouth
> frames. The MelBand-to-lock path, postprocess, or runtime drift is more
> plausible. One successful V2 reproduction does not isolate which one.

## Next falsifiable diagnostic

Keep the source, raw WAV, seed, resolution, frame grid, and graph fixed. First
compare V2 with and without only the final mux; the generated video stream
must be byte-identical, proving that muxing cannot affect mouth generation.
Then compare the V2 raw-audio lock path against the V5 MelBand lock path with
all other stages held fixed. Require completed history, downloaded output,
stream hashes, and visual mouth/teeth review for both arms.

Do not change the V5 production app while running that diagnostic.

