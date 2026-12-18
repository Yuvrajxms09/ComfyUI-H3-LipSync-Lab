# Ref2VA 24-FPS production decision and 30-FPS rejection — 2026-12-18

## Decision

The current production output contract remains **native 24 FPS**. The internal
30-FPS H3 generation lane is rejected for production use.

The rejection is based on the operator's visual review of the completed short
RDJ Iron Man + cleaned Rap God 30-FPS output. The output was visibly
artifacted and unusable: it produced broad, persistent open/teeth-heavy mouth
poses and generic transitions instead of stable syllable-timed articulation.
The extra frames made the motion smoother but did not make it correct. Do not
use that output as a quality reference or present 30 FPS as an improvement.

This is an acceptance decision, not a claim that the exact microscopic cause
of every artifact has been isolated. The result does not prove that the FPS
number alone caused the artifacts; it proves that the tested internal 30-FPS
configuration is not acceptable for production.

## Rejected short 30-FPS run

Run root:

```text
runs/ref2va_rdj_30fps_107grid_score_bias2_alignrestore_20261218/
```

Prompt ID: `9b1e7e21-edb7-45f2-98d3-4e1aba5bc676`

Endpoint:

```text
https://support-13279--modal-comfyui-h3-ref2va-score-bias-30fps--830faf.us-east.modal.run
```

The run was a real internal 30-FPS test, not a CreateVideo-only metadata
retag. It used the following otherwise-fixed settings:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- 25 `res_multistep`/simple steps, denoise `1.0`, seed `424242`;
- Score Bias 2: `bias=2.0`, `time_scale=8.0`;
- audio/reference coupling `.05/.15`, blocks `25..49`, energy gate enabled;
- exact audio lock;
- `LipForcingNotebookPostprocess` with notebook-parity AlignRestore;
- internal H3/VHS/CreateVideo rate set to 30 FPS;
- explicit 107-frame H3 grid.

The completed manifest is:

```text
runs/ref2va_rdj_30fps_107grid_score_bias2_alignrestore_20261218/run_manifest.json
```

The manifest and completed history prove execution, Score Bias 2, and the
postprocessor. The actual output files currently probe as:

| File | Canvas | FPS | Frames | Duration |
| --- | --- | ---: | ---: | ---: |
| `output/persistent_score_bias_notebook_alignrestore_01.mp4` | 1920x1088 | 30 | 107 | 3.566667 s |
| `output/persistent_score_bias_notebook_alignrestore_01_trimmed_to_input.mp4` | 1920x1088 | 30 | 107 | 3.566667 s |

The 107-frame run intentionally covers only the short 3.566667-second H3
timeline; the source cleaned Rap God WAV is 4.45 seconds. The manifest's
`trimmed_outputs` metadata incorrectly claims a 134-frame/4.466667-second
trimmed artifact for this run. That claim is stale or incorrect: `ffprobe` of
the actual file shows 107 frames and 3.566667 seconds. Future agents must use
the completed file's measured metadata, not that stale field.

Observed quality failure:

- the mouth is already in a broad open pose at the beginning;
- teeth/open-mouth shapes persist across high-energy audio regions instead of
  resolving into short, word-timed closures;
- transitions are broad and generic rather than syllable-specific;
- the result is visibly artifacted and was rejected as unusable by the
  operator;
- the face and scene are comparatively stable, so this rejection is about
  mouth/articulation quality rather than a Jude-style jaw/neck halo diagnosis.

## Valid 24-FPS production reference

The matched 24-FPS Score Bias 2 + AlignRestore run is:

```text
runs/ref2va_rdj_rapgod_1920x1088_score_bias2_alignrestore_24fps_141grid_20261218/
```

Its input-duration inspection output is:

```text
output/persistent_score_bias_notebook_alignrestore_01_trimmed_to_input.mp4
```

The manifest proves `score_bias_enabled=true`, `bias=2.0`, `time_scale=8.0`,
`fps=24`, `h3_generation_fps=24`, explicit H3 frame-grid `141`, and
`postprocess_node=LipForcingNotebookPostprocess`. This is the retained 24-FPS
reference for the same RDJ high-resolution Rap God case.

## Earlier 30-FPS 141-grid experiment

The separate 141-grid 30-FPS experiment remains historical evidence only:

```text
runs/ref2va_rdj_rapgod_1920x1088_score_bias2_alignrestore_30fps_experimental_20261218_retry3/
```

It also used true internal 30-FPS generation, Score Bias 2, and AlignRestore.
The independent native-FPS comparison found no timing or word-correspondence
advantage over 24 FPS. The later short 107-frame RDJ output added the decisive
operator acceptance result: visible artifacts and unusable quality. Therefore
the 30-FPS branch is closed for production.

## Agent rule

Do not launch, schedule, or recommend another 30-FPS H3 inference for this
workflow unless the operator explicitly reopens the FPS question with a new
falsifiable hypothesis. Do not normalize a 30-FPS file and call it a 24-FPS
comparison. Use the native 24-FPS contract and the selected Score Bias 2 +
AlignRestore runner for ordinary outputs. Keep any historical 30-FPS files
labelled experimental/rejected and never use them as production references.
