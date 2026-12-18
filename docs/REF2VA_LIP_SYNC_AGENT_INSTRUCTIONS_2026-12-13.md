# Ref2VA Lipsync Agent Instructions — Selected Score Bias 2 + AlignRestore Lane

Read `REF2VA_LIP_SYNC_FINAL_AUDIT_2026-12-13.md` before proposing any Ref2VA
lipsync work.
For the optional notebook-style pixel postprocessor, read
`REF2VA_LIPFORCING_POSTPROCESS_PARITY_20261217.md`. It is an artifact-control
layer, not a production baseline change or a phoneme-timing fix.
For the closed Jude/Rap God failure, read
`REF2VA_JUDE_RAPGOD_CANONICAL_DIAGNOSTIC_HANDOFF_2026-12-17.md` before making
any diagnosis, proposing a parameter sweep, or describing a root cause.
Read `MODAL_REF2VA_EXECUTION_RUNBOOK_2026-12-13.md` before any explicitly
authorized runtime work; it locks the correct source contract, Volume, GPU,
Torch/CUDA versions, schema preflight, and no-restart rule.

## Current status — Score Bias 2 + notebook postprocessing selected

On 2026-12-17 the operator selected the fixed Score Bias 2 lane plus the
notebook-parity post-decode mouth composite and `AlignRestore` as the default
output lane for this project. This selection is based on visual quality: Score
Bias 2 produces stronger, more useful lip/jaw movement on difficult edge cases,
while baseline and Score Bias are generally neck-and-neck on easier cases. The
operator's RDJ edge-case review found the Score Bias 2 result materially more
useful on the Discord/Despacito cases; the baseline showed little or no visible
lip movement in the weak comparisons. This is an operator visual verdict, not a
phoneme-level metric or a claim that Score Bias fixes the Jude + Rap God case.

The selected lane is still a fixed configuration, not permission for a sweep:

- Score Bias 2: bias `2.0`, temporal scale `8.0`;
- notebook-equivalent mouth composite followed by pinned `AlignRestore`;
- official Ref2VA, FP16 video VAE, FP32 audio VAE, dense/default attention;
- 25 steps, `res_multistep`, simple scheduler, seed `424242`;
- LipForcing latent mask, exact audio lock, coupling `.05/.15`, blocks `25..49`;
- energy gate enabled and reference subtraction steps `0..100`;
- no LoRA or acceleration adapter.

The native dense baseline remains the control/regression lane. Earlier
baseline-only locks in this file and in `REF2VA_BASELINE_ONLY_LOCK_2026-12-14.md`
are historical control rules; they do not override this explicit operator
selection. Never invoke the retired one-shot score-bias controller, use
`--detach`, rebuild the image, or redownload weights. Use only the persistent
Score Bias worker and the checked-in AlignRestore runner below.

The transcript-related branch is closed as well. The manually timed V4-style
prompt probe is documented separately and rejected: it used the correct
transcript for the exact input audio, but added generic motion without a
lipsync gain and showed regression risk versus the accepted baseline. No new
transcript render is authorized. Reopening requires an explicit scope change
for new learned conditioning or a new model path.

## Do not run

Do not run any new current-weight heuristic experiment:

- score-bias amplitude, time-scale, or window sweeps; use only fixed `2.0/8.0`;
- reference-key competition controls;
- per-block energy-gate refreshes or gate schedules;
- audio routing or nearest/window variants;
- residual gain, normalization, or reference-strength variants;
- arbitrary block/step schedules;
- generic attention backend, VAE, sampler, LoRA, crop, resolution, or mask
  changes. The only documented 2026-12-14 resolution exception was completed
  and is not an open sweep; read the direct-VHS and high-resolution audit
  documents before any future canvas request.

Do not open Modal, Colab, Chrome, or a new runtime merely to revisit these
ideas. Do not promote a result from aggregate MAE, filenames, tensor shapes,
or a visually plausible frame.

Do not run alternate transcript formats, ASR choices, timestamp precision,
prompt wording, or transcript segmentation sweeps. The transcript-related
branch is closed; these are not pending work items.

Do not promote or repeat the rejected V4-style prompt probe. The accepted dense
baseline remains the control/regression reference; the fixed Score Bias 2 plus
AlignRestore lane is the ordinary-output selection.

## Reopening criteria

Reopen only for a new trained Ref2VA checkpoint, a matching trained audio
adapter, a new learned conditioning/training objective, or a genuinely new
model path. A reopened test must:

1. create a new dated run root;
2. preserve the accepted dense baseline;
3. use one falsifiable tensor-level change;
4. for any genuinely reopened test, define whether a neutral control is needed;
   routine target-only output does not require one, but causal or
   behavior-changing claims do;
5. require completed histories, downloaded outputs, exact-WAV event sheets,
   normal-speed review, and upper-face/background preservation;
6. record one verdict and one next action only.

The existing Hemsworth score-bias output is historical evidence only. It must
not be retained as a case-specific production alternative or used for future
selection.

## 2026-12-14 cross-chat lock

For the exact Modal image/dependency contract, known failure modes, RDJ
provenance, and the final stop rule, read
`REF2VA_CROSS_CHAT_HANDOFF_2026-12-14.md`. Reuse the code-defined Modal
`image` only through the selected persistent Score Bias 2 + AlignRestore
runner or the persistent baseline control runner. Do not invoke the retired
one-shot score-bias transport or set `H3_SCORE_BIAS_*`; if neither reviewed
runner is available, stop before preflight. Do not use a generic/latest image,
a new
CUDA profile, a second ComfyUI install, or an invented restart path.

Color correction is explicitly out of scope for current lipsync work. The
historical mild brightness/transfer shift is not a pending action and must not
consume Modal credits. Do not reopen it unless the operator explicitly asks
for a separate color task.

## Routine target-only selected-lane policy

For ordinary user-requested renders and singing/rap characterization outputs,
generate the target arm only through the selected persistent Score Bias 2 +
AlignRestore runner. A neutral control is not a second production candidate
and should not be run by default. Use the dense baseline runner only when a
baseline control, regression comparison, or explicitly requested A/B is needed.

Use a neutral only for a separately authorized causal/engineering diagnostic
or an explicit operator request. A neutral control does not change the selected
Score Bias 2 + AlignRestore lane; it only determines whether a diagnostic
control is needed.

## Persistent Modal worker contract — 2026-12-16

The normal inference path is the two already-deployed persistent workers. Do
not create a temporary Modal runner per input, use Modal `--detach`, rebuild
the image, redownload weights, or invoke the retired one-shot
`h3_score_bias_check.py` controller when these workers are available. The full
procedure, endpoints, scheduler pattern, and Jude negative-case record are in
`REF2VA_PERSISTENT_MODAL_WORKERS_AND_JUDE_CASE_2026-12-16.md`.

The selected Score Bias 2 + AlignRestore worker is:

```text
app:      modal-comfyui-h3-ref2va-score-bias
endpoint: https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run
client:   scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py
proof:    completed manifest with score_bias_enabled=true, bias=2.0,
          time_scale=8.0, and postprocess_node=LipForcingNotebookPostprocess
```

The dense baseline control worker is separate:

```text
app:      modal-comfyui-h3-ref2va-persistent-v5
endpoint: https://support-13279--modal-comfyui-h3-ref2va-persistent-v5-com-3a1139.us-east.modal.run
client:   scripts/run_ref2va_persistent_lipforcing_alignrestore.py
proof:    completed manifest with score_bias_enabled=false and
          postprocess_node=LipForcingNotebookPostprocess
```

Use the selected Score Bias 2 + AlignRestore worker for ordinary output. Use
the baseline worker for controls and regression comparisons; it is never the
selected output lane. For a batch, the sequential scheduler must call one
persistent client, wait for its
internal completed-history/download return, mark the case complete, then call
the next case. Save `scheduler_status.json`, per-case logs, prompt IDs,
histories, manifests, and MP4s. If the chat is going to end, run the checked-in
scheduler under a local supervisor such as `nohup`; the scheduler continues
the sequence without chat polling and the saved state is the source of truth.

## Jude Bellingham negative case

The Jude source is
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-video.mp4`.
The cleaned Rap God and unclean Rap God Jude cases were both reviewed and both
were rejected as **very bad lipsync**. The outputs and provenance are in
`runs/ref2va_jude_480p_rapgod_*_20261216/`,
`runs/ref2va_jude_inputaudio_*_20261216/`, and the consolidated record linked
above. Do not use either Jude case as a positive quality example or confuse the
unclean file `input-audio-55.1s-to-59.1s.wav` with the cleaned Rap God WAV.

## Rap God/Jude evidence lock — 2026-12-16

Read the full evidence ledger at
runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md before making
any claim about this failure. This is a closed documentation record; it does
not authorize a new inference.

The matched output-neutral trace used the same cleaned Rap God WAV on Leo
576x576, Jude 576x1024, RDJ low 1248x704, and RDJ high 1920x1088. The
persistent baseline contract was fixed: official Ref2VA, FP16 video VAE,
FP32 audio VAE, dense attention, LipForcing, exact audio lock, 25-step
res_multistep/simple, seed 424242, audio/reference .05/.15, gate on, and
score_bias_enabled=false. Prompt IDs were c4ffbc38-236c-4b11-95cc-f575e94943cb,
149b691c-10a7-4204-90eb-076fe618b992, 504c1eca-005b-4966-8836-60f54284233d,
and 6e32c28c-7242-428b-bb20-5699a377815d respectively.

Key metrics: early masked audio/reference RMS and cancellation ratio were
Leo .9927/3.4492/.8119, Jude .9746/3.3331/.8113, RDJ low .9278/3.2490/.8127,
and RDJ high .9587/3.2639/.8083; early gates were .9855/.9761/.9788/.9824.
Global mask means/active fractions were Leo .11234/13.44%, Jude .09385/11.36%,
RDJ low .03408/4.11%, and RDJ high .02979/3.58%.

Interpretation lock:

- Jude works with Despacito/Discord and other audios; therefore Jude source
  failure and mask failure are not established.
- Rap God works on Leo and three nominal 1920x1080 videos whose H3 output grid
  was 1920x1088; therefore Rap God failure and high resolution alone are not
  established.
- RDJ low works while RDJ high fails; resolution/context is a contributor in
  that RDJ case, not a universal explanation for Jude.
- The four-way trace was not a same-source Jude Rap God versus good-audio A/B.
  It rules out transport/gate/residual absence but cannot prove the exact
  pair-level tensor mechanism.

Use the phrase source-audio-context interaction as the evidence-level summary.
Do not present source-conditioned learned mapping as a confirmed microscopic
root cause. Do not claim a current-baseline Jude fix. Do not run new
inference, strength/reference/gate sweeps, or Score Bias tests unless the
operator explicitly reopens the scope.

## Corrected 2026-12-17 high-resolution control matrix

The three successful high-resolution controls were nominal `1920x1080` cases
whose actual H3 output grid was `1920x1088` after 32-pixel alignment: **Let
Them**, **What Makes People Attractive**, and **How to Make Mean Women Tiptoe**.
The operator reports good/very good results for all three on cleaned Rap God,
cleaned Despacito, and Discord. Do not relabel these as `1504x1088`.

Use this matrix when handing context to another agent: Leo `576x576` + Rap God
good; Jude `576x1024` + Rap God very bad but Jude + Despacito/Discord good/very
good; RDJ low `1248x704` + Rap God good; RDJ high `1920x1088` + Rap God bad; and
all three nominal `1920x1080` / generated `1920x1088` controls + Rap God good.
The evidence-level conclusion is source-audio-context interaction. The full
trace metrics and direct diagnostic output links are in
`runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md`.

The high-resolution Rap God artifacts are under
`runs/ref2va_vhs_three_1920x1088_rapgod_baseline_score_bias2_sequential_20261216_run2/`;
the Despacito/Discord artifacts are under
`runs/ref2va_vhs_three_1920x1088_despacito_discord_score_bias2_sequential_20261216/`.
The latter scheduler record has five completed manifests and one submitted
case without a completion manifest; retain the operator's visual report but do
not claim the sixth case as machine-completed proof.

## Isolated 30-FPS H3 generation experiment — 2026-12-18

The production contract remains 24 FPS. A separate experimental worker was
deployed as `modal-comfyui-h3-ref2va-score-bias-30fps-experimental` at
`https://support-13279--modal-comfyui-h3-ref2va-score-bias-30fps--830faf.us-east.modal.run`.
This was a true internal 30-FPS H3 generation test, not a CreateVideo-only
retag: the H3 node duration expression, VHS input rate, frame/audio temporal
scale, exact-audio-lock mapping, and CreateVideo rate were all 30 FPS. The
audio latent rate stayed 40 Hz, so the experimental frame scale was 40/30.

Matched case: RDJ Iron Man source at `1920x1088` with the exact prior failing
4.45-second cleaned Rap God WAV, official Ref2VA, FP16 video VAE, FP32 audio
VAE, dense attention, 25 `res_multistep`/simple steps, seed `424242`, Score
Bias 2 (`bias=2.0`, `time_scale=8.0`), coupling audio/reference `.05/.15`,
blocks `25..49`, energy gate on, exact audio lock, and
`LipForcingNotebookPostprocess` AlignRestore. Prompt ID:
`4db867d4-9c7f-4ad7-aadb-7ce618140703`.

The H3-valid internal sequence was 141 frames at 30 FPS / 4.7 seconds
(17k+5 grid), with cloned last-frame and padded-audio tail. The downloaded raw
output is
`runs/ref2va_rdj_rapgod_1920x1088_score_bias2_alignrestore_30fps_experimental_20261218_retry3/output/persistent_score_bias_notebook_alignrestore_01.mp4`.
The inspection copy is the same output trimmed to 134 frames at 30 FPS with
the original mono audio:
`persistent_score_bias_notebook_alignrestore_01_trimmed_to_input.mp4` in the
same directory. Its verified video is 1920x1088, 30 FPS, 134 frames, and
4.466667 seconds; the audio is 4.45 seconds plus only the frame-grid tail.
The completed manifest is `run_manifest.json` in that run root and proves
`score_bias_enabled=true`, `fps=30`, `h3_generation_fps=30`, and the
postprocessor node. This is an experimental result only; do not change the
24-FPS production default or generalize quality from one render.

For the exact list of audio identities already run on Jude and reusable audio
files characterized on other sources, read the `Jude audio inventory —
2026-12-17` section in
`docs/REF2VA_FRESH_CHAT_HANDOFF_2026-12-16.md`. Do not infer audio identity
from a directory name; use the manifest path, exact WAV path, hash, and fitted
duration recorded there.

## Matched 24-FPS forced-grid follow-up — 2026-12-18

To remove the invalid/truncated transport confound from the earlier 24-FPS
comparison, the same RDJ source and exact 4.45-second cleaned Rap God WAV used
by the 30-FPS experiment were run through the ordinary Score Bias 2 + AlignRestore
worker with an explicit valid H3 frame grid of 141 frames. Because 141 frames at
24 FPS is 5.875 seconds, the internal generation timeline contains the required
cloned-source-frame and padded-audio tail. This is a controlled forced-grid
experiment, not a change to the normal 24-FPS production duration policy.

Worker endpoint:
`https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run`.
Prompt ID: `a8fa67b8-2a67-44d3-8fd6-d31d72de263e`.
The run used official Ref2VA, FP16 video VAE, FP32 audio VAE, dense attention,
25-step `res_multistep`/simple, seed `424242`, Score Bias 2 (`2.0`, time scale
`8.0`), coupling `.05/.15`, blocks `25..49`, energy gate on, exact audio lock,
and `LipForcingNotebookPostprocess` AlignRestore.

Run root:
`runs/ref2va_rdj_rapgod_1920x1088_score_bias2_alignrestore_24fps_141grid_20261218/`.
The full H3 output is 1920x1088, 24 FPS, 141 frames, 5.875 seconds. The
inspection copy is
`output/persistent_score_bias_notebook_alignrestore_01_trimmed_to_input.mp4`:
1920x1088, 24 FPS, 107 frames, 4.458333 seconds, with the original 4.45s mono
audio. `run_manifest.json` proves `score_bias_enabled=true`,
`h3_frame_grid_override=141`, `fps=24`, and
`postprocess_node=LipForcingNotebookPostprocess`.

## 30-FPS production rejection — 2026-12-18

The internal 30-FPS branch is now rejected for production. The short RDJ
107-frame output under
`runs/ref2va_rdj_30fps_107grid_score_bias2_alignrestore_20261218/` used true
30-FPS H3 generation, Score Bias 2, and `LipForcingNotebookPostprocess`, but
the operator reviewed it as visibly artifacted and unusable. The observed
failure was broad, persistent open/teeth-heavy mouth motion with generic
transitions rather than reliable syllable-timed articulation. 30 FPS did not
provide a defensible timing or word-correspondence gain.

The actual short output probes as 1920x1088, 30 FPS, 107 frames, 3.566667 s.
The manifest's stale `trimmed_outputs` entry claiming 134 frames and 4.466667
s must not be used as provenance; always verify the downloaded MP4 with
`ffprobe`. The full record is
`docs/REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md`.

Do not launch or recommend 30-FPS H3 inference for this workflow unless the
operator explicitly reopens the FPS question. Use native 24 FPS for production
and label all existing 30-FPS outputs experimental/rejected.
