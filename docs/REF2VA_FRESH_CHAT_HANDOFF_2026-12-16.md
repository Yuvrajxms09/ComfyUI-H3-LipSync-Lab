# MiniMax H3 Ref2VA lipsync — fresh-chat handoff

Date: 2026-12-16  
Workspace: `/Users/yuvraj/Desktop/minimax_h3`

This is the compact continuation handoff for a new agent. The root workspace
copy is `MINIMAX_H3_FRESH_CHAT_HANDOFF_2026-12-16.md`; this repository copy is
kept beside the worker instructions so an agent working from the custom node
repository sees the same state.

## Read before acting

Read, in order:

1. `/Users/yuvraj/Desktop/minimax_h3/AGENTS.md`
2. `/Users/yuvraj/Desktop/minimax_h3/MINIMAX_H3_FRESH_CHAT_HANDOFF_2026-12-11.md`
3. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`
4. `docs/REF2VA_PERSISTENT_MODAL_WORKERS_AND_JUDE_CASE_2026-12-16.md`
5. `docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`
6. `/Users/yuvraj/Desktop/minimax_h3/runs/ref2va_jude_inputaudio_comparison_20261216/README.md`
7. `docs/REF2VA_JUDE_RAPGOD_CANONICAL_DIAGNOSTIC_HANDOFF_2026-12-17.md`
8. `docs/REF2VA_LIPFORCING_POSTPROCESS_PARITY_20261217.md`

Initial review is read-only. Do not open Chrome, Colab, Modal, or a new
runtime, and do not render, until the operator explicitly requests execution.

## Dense baseline control and selected output lane

The dense native Ref2VA path is the fixed control/regression configuration:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- VHS direct-load graph with a 32-aligned output canvas;
- LipForcing latent mask and exact audio lock;
- 25 steps, `res_multistep`, simple scheduler, denoise `1.0`, seed `424242`;
- `MiniMaxH3AudioReferenceCoupling`: audio `.05`, reference `.15`, blocks
  `25..49`, normalized residuals, energy gate enabled, reference subtraction
  steps `0..100`;
- no LoRA or acceleration adapter.

The dense baseline remains the control/regression arm. On 2026-12-17 the
operator selected the fixed Score Bias 2 + notebook-parity post-decode
composite/`AlignRestore` lane for ordinary output because it gives stronger,
more useful lip/jaw movement on difficult edge cases. On easier videos the two
lanes are generally neck-and-neck. The operator's RDJ Discord/Despacito review
found the Score Bias 2 result materially better, while the baseline showed
little or no visible lip movement in the weak comparison. This is a visual
operator verdict, not phoneme-level timing proof, and it does not rescue the
known Jude + Rap God failure.

Do not invoke the retired `h3_score_bias_check.py` transport, sweep the bias or
time scale, rebuild the image, redownload weights, or use Modal `--detach`.
Use the persistent Score Bias worker with
`scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py` for the
selected lane. Use the baseline client only for a documented control or
regression comparison.

Routine target-only output does not require a neutral control. A neutral
control is only for a new causal/engineering claim or when explicitly asked.

## Persistent Modal workers

Use the already deployed workers. Do not launch temporary runners when these
services are available. Both use the validated image, Volume
`hf-hub-cache-ref2va-lipsync`, `RTX-PRO-6000`, ComfyUI `0.39.0`, and Torch
`2.10.0+cu130`. Snapshots are disabled. A cold start after idle is expected.

### Baseline worker

```text
app:      modal-comfyui-h3-ref2va-persistent-v5
endpoint: https://support-13279--modal-comfyui-h3-ref2va-persistent-v5-com-3a1139.us-east.modal.run
client:   scripts/run_ref2va_persistent_baseline.py
proof:    completed run_manifest.json with score_bias_enabled=false
```

### Experimental Score Bias 2 worker

```text
app:      modal-comfyui-h3-ref2va-score-bias
endpoint: https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run
client:   scripts/run_ref2va_persistent_score_bias.py
fixed:    bias=2.0, time_scale=8.0
proof:    completed run_manifest.json with score_bias_enabled=true
```

### Selected Score Bias 2 + AlignRestore runner

```text
client:   scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py
fixed:    bias=2.0, time_scale=8.0
post:     LipForcingNotebookPostprocess
proof:    completed run_manifest.json with score_bias_enabled=true,
          bias=2.0, time_scale=8.0, and postprocess_node set
```

The postprocessor performs the notebook-equivalent aligned mouth composite and
pinned `AlignRestore` paste-back. It is a pixel-space preservation layer; it
does not alter H3 conditioning or independently prove better phoneme timing.

Never label a file “baseline” from its filename alone. Verify the completed
manifest and the worker/client used. A queued prompt or a prompt ID is not
completion proof; require completed `/history/{prompt_id}`, downloaded media,
and the manifest.

## Sequential scheduling

For a batch, use a checked-in sequential scheduler that invokes the correct
persistent client, waits for completed history and download, records the case,
and only then starts the next case. Save `scheduler_status.json`, per-case
logs, prompt IDs, histories, manifests, and MP4s. Stop on the first failure.

If the local chat ends, run the scheduler under a local supervisor rather than
Modal detach:

```sh
nohup .venv/bin/python scripts/<checked-in-sequential-scheduler>.py \
  > runs/<batch>/scheduler.log 2>&1 &
echo $! > runs/<batch>/scheduler.pid
```

The next agent should inspect durable scheduler state rather than repeatedly
polling from chat.

## Current source/audio inventory

### Jude Bellingham negative case

Source:
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-video.mp4`

Cleaned Rap God:
`runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav`

Unclean Rap God:
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-audio-55.1s-to-59.1s.wav`

Completed outputs:

- cleaned baseline: `runs/ref2va_jude_480p_rapgod_baseline_576x1024_20261216/output/persistent_baseline_01.mp4`
- cleaned Score Bias 2: `runs/ref2va_jude_480p_rapgod_score_bias2_576x1024_20261216/output/persistent_score_bias_01.mp4`
- unclean baseline: `runs/ref2va_jude_inputaudio_baseline_576x1024_20261216/output/persistent_baseline_01.mp4`
- unclean Score Bias 2: `runs/ref2va_jude_inputaudio_score_bias2_576x1024_20261216/output/persistent_score_bias_01.mp4`

Both cleaned and unclean Jude cases were reviewed as **very bad lipsync** and
rejected. The unclean rerun staged 96 frames / 4.0 seconds but downloaded 90
frames / 3.75 seconds; the missing final 0.25 seconds is an output-contract
discrepancy and must not be treated as tested evidence.

### Other established inputs

- RDJ normalized source:
  `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_iron_man_quote_1920x1080_24fps_107f.mp4`
- Tom Holland prepared source:
  `runs/ref2va_score_bias_selection_inputs_20261213/inputs/videos/tom_holland_576x320_107f.mp4`
- Titanic Leo prepared source:
  `runs/ref2va_score_bias_selection_inputs_20261213/inputs/videos/titanic_leo_576x576_107f.mp4`
- cleaned Rap God:
  `runs/ref2va_melband_clean_rap_god_20261213/rap_god_vocals_32k_mono.wav`
- cleaned Despacito:
  `runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav`
- cleaned DemoDay15:
  `runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav`
- cleaned man-speak and Discord fits:
  `runs/ref2va_rdj_audio_fit_20261215/`
- Love2 and other singing/audio-fit inputs:
  `runs/ref2va_score_bias_selection_inputs_20261213/inputs/audio_fit/` and
  `runs/ref2va_tom_holland_singing_baseline_20261213/`
- complete source/audio catalog:
  `runs/ref2va_singing_audio_source_catalog_20261213/`

Every render record must state source, audio and cleaning status, fitted
duration, resolution, steps, worker endpoint, prompt ID, completed history,
output path, and manifest proof.

## 2026-12-17 selected-lane evidence

The complete 17-case Score Bias 2 + AlignRestore batch is recorded under
`runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/`. All 17 cases
completed with downloaded MP4s, `score_bias_enabled=true`, fixed bias `2.0`,
time scale `8.0`, and `LipForcingNotebookPostprocess`. The scheduler used two
separate persistent Score Bias workers and strictly sequential lanes.

The matched three-case baseline + AlignRestore RDJ control is recorded under
`runs/ref2va_rdj_baseline_alignrestore_sequential_20261217/`; all three cases
completed with `score_bias_enabled=false` and the same postprocessor.

Decision: use Score Bias 2 + AlignRestore for selected ordinary outputs because
the operator values its stronger movement on difficult cases. Keep the dense
baseline + AlignRestore outputs as the control. Do not generalize this to a
universal timing fix: the Jude + cleaned/unclean Rap God cases remain very bad
under both arms, and the evidence-level diagnosis remains
source-audio-context interaction.

## Jude audio coverage and reusable audio inventory — 2026-12-17

### Audio actually run on Jude

All entries below used the same Jude source at `576x1024`; the listed baseline
and Score Bias arms are separate completed renders unless noted.

| Audio | Exact staged file | Jude runs | Jude verdict/status |
| --- | --- | --- | --- |
| Cleaned Rap God | `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav` | Baseline, Score Bias 2, plus strength/reference/gate batch | Very bad; negative case. The coupling batch used the same Rap God content and tested `.05/.10/.20` audio, reference `0/.15/.30/1.0`, and gate on/off. |
| Unclean Rap God | `/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-audio-55.1s-to-59.1s.wav` | Baseline and Score Bias 2 | Very bad; 4.000 s stereo/48-kHz input. Downloaded outputs were 3.75 s, so the missing final 0.25 s is not evidence. |
| Cleaned Despacito | `runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav` | Baseline and Score Bias 2 | Good/very good per operator review. |
| Discord voice | `runs/ref2va_rdj_audio_fit_20261215/discord_voice_first4p45_32k_mono.wav` | Baseline and Score Bias 2 | Good/very good per operator review. |
| Chris Evans voice | `runs/cloud_h3_tom_holland_coupling_short_ab_20261211/inputs/chris_evans_4p45s_32k_mono.wav` | Baseline and Score Bias 2 | Completed; no separate Jude quality verdict is recorded in the current ledger. |
| Cleaned DemoDay15 | `runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav` | Baseline and Score Bias 2 | Completed; no separate Jude quality verdict is recorded in the current ledger. |

Neutral-silence controls also exist for the cleaned Rap God strength tests, but
they are diagnostic controls, not usable speech/audio candidates:
`runs/ref2va_jude_clean_rapgod_neutral_controls_20261216/`.

### Other already-used audio candidates available for Jude

These were used successfully or characterized on other Ref2VA sources and are
available as H3-fit files for a future explicitly authorized Jude run. They
have not been run on Jude in the current ledger:

| Audio | Ready-to-use file | Previously used/characterized on |
| --- | --- | --- |
| Tom Cruise voice | `runs/cloud_h3_tom_holland_coupling_short_ab_20261211/inputs/tom_cruise_4p45s_32k_mono.wav` | Titanic Leo, Tom Holland, and other accepted Ref2VA comparisons |
| Emily Rap God clip | `runs/cloud_h3_titanic_4s_20261211/emily_rap_god_audio_ab/inputs/emily_rap_god_4s_32k_mono_h3fit.wav` | Titanic Leo and Hemsworth; distinct from the failing canonical Rap God clip |
| Output (8) singing clip | `runs/ref2va_tom_holland_singing_baseline_20261213/output_8_extracted_fit445/inputs/output_8_extracted_first_4p45s.wav` | Titanic Leo singing baseline characterization |
| Love2 | `runs/ref2va_score_bias_selection_inputs_20261213/inputs/audio_fit/tom_holland_love2_4p450000s_32k_mono.wav` | Tom Holland baseline/Score Bias comparison |
| Umbrella excerpt | `runs/ref2va_tom_holland_singing_baseline_20261213/umbrella_00m20_00m25_fit445/inputs/umbrella_00m20_00m25_first_4p45s.wav` | Tom Holland singing baseline characterization |
| Cleaned man-speak | `runs/ref2va_rdj_audio_fit_20261215/man_speak_first4p45_cleaned_32k_mono.wav` | RDJ and other historical Ref2VA speech cases |

The complete catalog is
`runs/ref2va_singing_audio_source_catalog_20261213/README.md`. Do not treat
similarly named source files as interchangeable: the canonical Rap God,
unclean Rap God, and Emily Rap God are different assets with different hashes
and durations. Any future Jude run must record the exact WAV hash and fitted
duration before submission.

## Current quality assessment

- Dense baseline + AlignRestore is the control/regression reference. The
  selected ordinary-output lane is Score Bias 2 + AlignRestore because it
  gives stronger movement on difficult edge cases; easier videos are generally
  neck-and-neck.
- Jude Bellingham + cleaned Rap God and Jude Bellingham + unclean Rap God are
  both very bad and rejected.
- RDJ + Rap God at `1920x1088` is a known bad high-resolution case; the
  `704`-class RDJ result is the stronger reference. High resolution is not
  universally bad, but is unreliable on some sources.
- Score Bias 2 usually makes mouth/teeth motion stronger or broader. The
  operator selected the fixed `2.0/8.0` lane for ordinary output because that
  movement is more useful on difficult cases. This remains a visual quality
  decision, not a universal timing guarantee.
- Do not infer a result from a filename, directory name, queued request, or
  plausible graph. Use the completed manifest and visual/evidence review.

## New-agent decision rule

Before a new render, write one hypothesis, one changed variable, exact
source/audio duration contract, resolution, worker endpoint, expected output,
and hard failure condition. After completion, save the full run record and one
blunt verdict. Do not start another current-weight branch merely because a
result looks plausible.

## 2026-12-16 Jude cleaned Rap God coupling batch

The operator explicitly requested a sequential value test on the Jude
Bellingham + canonical cleaned Rap God negative case. The complete ledger is
`runs/ref2va_jude_clean_rapgod_coupling_batch_20261216_padded/README.md`.

The first direct-4.040813-second attempt is retained as a transport failure:
the graph requested the reviewed 4.45-second/107-frame H3 reference while the
runner staged 97 source frames, so Ref2VA returned 90 frames/3.75 seconds.
The corrected batch used the exact canonical waveform plus zero tail padding,
107 frames, and passed the output contract for all seven sequential cases.

Tested on the persistent baseline worker with all production settings fixed:
audio `.05/.10/.20` at reference `.15`, reference `0/.30/1.0` at audio `.05`,
and gate off at `.05/.15`. `.30` produced severe black mouth/teeth artifacts;
`1.0` collapsed the lower face into blocky blur; audio `.10/.20` increased
mouth motion but reduced event localization and increased source-mouth drift;
reference `0` and gate off did not rescue the case. Three matched silence
controls confirmed that stronger audio mostly broadened generic motion.

Decision: no tested strength or gate value fixes Jude + cleaned Rap God. Keep
the production `.05/.15` baseline unchanged. The only next falsifiable probe,
if reopened, is one Ref2VA `audio_routing=nearest` test with `.05/.15`, gate on,
and all other settings fixed; require improved event localization without
neutral/off-event drift.

## 2026-12-16 Jude alternate-audio baseline batch

The operator requested the Jude source with cleaned Despacito and Discord
audio using the persistent baseline only. Both cases completed sequentially
under `runs/ref2va_jude_baseline_audio_batch_20261216/` with the accepted
`.05/.15` coupling, dense native Ref2VA graph, 576x1024, 25 steps, and the
corrected 107-frame/4.458333-second contract. Both manifests prove
`score_bias_enabled=false`.

Outputs:

- cleaned Despacito: `cases/jude_cleaned_despacito_baseline/output/persistent_baseline_01.mp4`, prompt `5835bf53-52f3-45fb-86e5-b4b240af2455`
- Discord: `cases/jude_discord_baseline/output/persistent_baseline_01.mp4`, prompt `384bb160-668d-4c0d-9481-9671728c6147`

Execution verdict: completed and contract-valid. The operator subsequently
reviewed both outputs as good/very good lipsync examples; retain that as the
visual verdict for the Jude alternate-audio controls.

## 2026-12-16 Rap God cross-source failure diagnosis

The operator's current visual assessment is broader than the Jude-only entry:
the reviewed non-Rap-God audio cases lip-sync well, while the specific Rap God
excerpt family gets only sparse/partial word alignment on Jude Bellingham, RDJ,
and Chris Hemsworth. Chris Evans is currently assessed as an average/intermediate
result. The operator reports good Rap God lip-sync on Titanic Leo, Let Them, How
to Make Mean Women Tiptoe, and What Makes People Attractive. The defect is
therefore an audio–source interaction, not a universal Rap God failure. This is
a quality assessment of the reviewed cases; it does not claim that every
historical source/audio pair was re-reviewed in one matrix.

The cleaned asset is `rap_god_vocals_32k_mono.wav`, extracted from
`lipsync/song_audios/rap_goddd.mp3`, then transported as a 4.450-second PCM16
mono 32-kHz file with digital-silence padding. The unclean Jude asset is a
different 4.000-second stereo benchmark WAV. Both fail in the operator's
review. The successful Emily Rap God case is a different extracted clip and
does not contradict this track-specific result.

The graph, exact audio lock, and staged audio contract are verified, and the
Jude strength sweep found no rescue: larger audio strength creates broader
motion and more source-mouth drift, while reference `1.0` damages the lower
face. Score Bias 2 increases available audio-key emphasis but cannot repair a
diffuse or poorly aligned learned audio representation, so it produces
stronger mouth/teeth motion without reliable word timing.

The earlier working hypothesis was a source-dependent learned audio-conditioning
or temporal-representation interaction. It remains a hypothesis, not a proven
microscopic cause. The evidence-level classification is the narrower
source-audio-context interaction: the same Rap God transport succeeds on some
sources and fails on others, while Jude succeeds with other audios. The RDJ
1920x1088 result has a resolution/context confound, but that cannot explain
Jude because Jude fails at 576x1024 and other sources succeed at nominal
1920x1080 / generated 1920x1088.
The first-two-seconds observation is not explained by missing audio transport:
the cleaned WAV has strong H3 events at frames `6`, `14`, and `29`, and the
same byte-identical file was used by successful Leo/landscape and failed
Jude/RDJ runs. The code audit lists source queries, audio residual routing,
energy gating, moving-reference subtraction, and LipForcing weights as possible
interaction sites; the trace did not isolate which one is causal.

The operator also reports a resolution interaction on RDJ: the same Rap God
case works well at the reviewed 704-class and `960x544` lower-resolution
canvases, but fails at the approximately 1080-short-edge `1920x1088` canvas.
Jude still fails at `576x1024`, so low resolution is not a universal fix. The
failure matrix must therefore treat source identity and resolution jointly;
do not reduce the diagnosis to either “Rap God is bad” or “1080p is bad.”

The full evidence and its limits are recorded in
`runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md`. No new test is
authorized by this historical section.

### Permanent no-repeat lock for the Rap God failure

The Jude cleaned Rap God coupling batch is now a closed negative-result
reference. It already tested audio `.05/.10/.20`, reference `0/.15/.30/1.0`,
energy gate on/off, normalized residuals, and the fixed `25..49` block range.
Higher audio strength only broadened motion and increased source-mouth drift;
reference `.30` damaged the mouth/teeth, reference `1.0` caused lower-face
collapse, and reference `0` or gate-off did not restore timing. Fixed Score Bias
2 increased available audio-key emphasis but did not produce a defensible
timing improvement or solve Jude/RDJ/Hemsworth.

Do not repeat generic audio-strength, reference-strength, gate, routing, block,
or fixed Score Bias 2 sweeps for this failure. Any future work must begin with
the output-neutral trace test in the diagnosis README or introduce a genuinely
new mechanism with one falsifiable hypothesis. Do not alter the accepted `.05/.15`
production baseline based on another unguided parameter result.

## 2026-12-16 output-neutral Leo/Jude trace result

The requested matched trace was completed on the persistent baseline worker,
with the same cleaned Rap God WAV in both cases. The transport is PCM16 mono,
32 kHz, 4.450 seconds, SHA-256
`2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6`.
Leo used `576x576`; Jude used `576x1024`; both used 107 frames, seed `424242`,
25-step `res_multistep`/simple sampling, official Ref2VA, FP16 video VAE,
FP32 audio VAE, dense attention, LipForcing, exact audio lock, `.05/.15`
coupling, energy gate on, global routing, reference steps `0..100`, and
`score_bias_enabled=false`.

- Leo prompt `de0570e2-97e3-4a89-bf55-d085698fd5ef`; run directory
  `runs/ref2va_rapgod_trace_leo_vs_jude_20261216/leo/`.
- Jude prompt `46a43435-38cd-43b1-947d-50b925b940c3`; run directory
  `runs/ref2va_rapgod_trace_leo_vs_jude_20261216/jude/`.
- Both histories completed and both downloaded outputs are present. Trace
  artifacts were retrieved through the run-tag marker using
  `scripts/download_h3_trace.py`.

Strict output-neutral tracing selected blocks `25,37,44,49` and steps `2,12,22`.
It captured mask metadata, total block/segment trajectory residuals, and source
drift. Native cross-stream attention capture was disabled, so no native audio
key-mass or key-time claim is made from this run.

The approximate first-two-second editable-mask results were Leo mean `0.10599`
with `12.08%` active rows and Jude mean `0.09350` with `10.84%` active rows.
Jude has slightly less editable coverage, but not an early all-mask blackout;
the mask remained stable over the captured steps. Mean block residuals showed
the clearest divergence at late block 49: Jude `ref_img` `1.6423` versus Leo
`1.3527` (about 21% higher), while Jude audio was `1.0591` versus Leo `1.0157`
(about 4% higher). These are whole-segment block trajectory metrics, not
isolated custom residuals, and do not prove signed cancellation. Whole-latent
source drift was lower for Jude than Leo in the early buckets, so it is not a
mouth-specific metric or a lipsync score.

Decision: audio transport and early editable-row availability are present. The
trace supports a source-conditioned trajectory/reference interaction, with
slightly lower Jude mask coverage and stronger late reference/video movement,
but it does not identify whether early native audio selection or post-attention
audio/reference cancellation is decisive. The one next test is diagnostic-only
instrumentation of custom audio residual, gate, reference residual, signed
cancellation, and native editable-video-to-audio key mass/time on the same pair.
Do not repeat strength/reference/gate/Score Bias sweeps.


## 2026-12-16 final Rap God root-cause diagnostic

The output-neutral diagnostic matrix is complete under
\`runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md\`. It used the
same cleaned Rap God PCM16 mono 32-kHz WAV (4.450 s, SHA-256
\`2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6\`) on
four completed persistent-baseline runs:

- successful Titanic Leo, \`576x576\`;
- failing Jude, \`576x1024\`;
- successful RDJ low, \`1248x704\`;
- failing RDJ high, \`1920x1088\`.

All four used the official Ref2VA checkpoint, FP16 video VAE, FP32 audio VAE,
dense attention, 25-step \`res_multistep\`/simple sampling, seed \`424242\`,
LipForcing, exact audio lock, coupling \`.05/.15\`, energy gate on, reference
steps \`0..100\`, and \`score_bias_enabled=false\`. Every history completed and
every trace was retrieved through its server-side marker.

### Conclusion before any future test

The completed trace rules out missing audio transport, duration mismatch,
missing exact audio lock, an early gate blackout, and an absent custom residual
for the four tested cases. It does not prove that any one of source, mask,
audio, resolution, or coupling is the microscopic cause. RDJ high does show a
measured packed-context difference from RDJ low: target-audio share falls from
\`.591%\` to \`.344%\`, and editable attention shifts toward target-video rows.
That is a resolution/context contributor for RDJ, not a universal explanation.
Jude has aligned target/reference grids and slightly lower mask coverage than
Leo, but the trace does not establish a Jude-specific tensor failure.

Qwen vision contributes reference/video conditioning and text hidden states; it
is not a phoneme recognizer. H3 exposes audio-VAE rows to the packed DiT
attention system. The coupling node is a residual-amplitude heuristic, not a
learned phoneme-to-mouth mapper. These architectural facts explain why
strength, gate, and Score Bias changes can alter motion without guaranteeing
timing, but they do not identify the failing pair's exact internal cause.

### Engineering decision

The manager-level evidence statement is:

> The current Ref2VA system shows a source-audio-context interaction. Rap God
> is transported and injected in the tested cases, but word-level mouth timing
> is reliable only for some source/audio/canvas combinations. RDJ high also
> enters a measured target/reference token-grid asymmetry; this explains a
> contributor in RDJ, not Jude's complete pair-level mechanism.

Do not repeat current-weight audio-strength, reference-strength, energy-gate,
routing, block-range, or fixed Score Bias 2 sweeps. The previous experiments
already established that higher audio strength broadens motion and source-mouth
drift, reference \`1.0\` damages the lower face, gate-off/reference-zero does not
restore timing, and Score Bias 2 increases movement without defensible word
timing. This is now a permanent no-repeat lock.

No current-baseline fix is established. Until the operator explicitly reopens
testing with a new falsifiable mechanism, the dense native Ref2VA baseline
remains production and no parameter sweep is authorized.

## Qualification: successful high-resolution Rap God counterexamples

The successful baseline runs named **What Makes People Attractive**, **How to
Make Mean Women Tiptoe**, and **Let Them** were the nominal \`1920x1080\`
high-resolution cases; the H3 graph generated them on the \`1920x1088\`
32-aligned grid. They used the same cleaned Rap God WAV. Their success means
high resolution is not a sufficient failure condition. Do not relabel these
cases as \`1504x1088\`.

Using the current \`adapt_canvas\` rules, those runs still have a larger
target grid than reference grid. The fixed 356 audio rows therefore compete
with a larger target-token mass. This makes resolution a context-load stress
factor. It does not explain why some sources remain successful.

The current evidence supports only a source-audio-context interaction under
variable packed-context load. RDJ high has a measured context-load difference,
but the successful nominal 1920x1080 / generated 1920x1088 sources show that
resolution alone is insufficient.
Jude fails at 576x1024 with aligned target/reference grids, so resolution alone
cannot explain Jude. A source-conditioned learned-mapping failure remains a
hypothesis label, not a confirmed microscopic cause.

An RDJ-only comparison at the same nominal 1920x1080 / generated 1920x1088
contract could separate a resolution contribution from an RDJ-source
contribution, but it is not authorized by this documentation-only request and
would not diagnose Jude. Do not schedule it implicitly.

## 2026-12-16 correction: Rap God edge-case ledger

No additional inference is authorized from this section. The observations must
be interpreted as a matrix; no single isolated cause is established.

| Case | Result | Interpretation |
| --- | --- | --- |
| Jude 576x1024 + cleaned Despacito or Discord | Good/very good, per completed baseline batch | Jude is not globally unusable and the source is not sufficient to predict failure |
| Jude 576x1024 + cleaned Rap God | Very bad; only some words align and useful motion is weak in roughly the first two seconds | Rap God-specific Jude failure |
| Jude 576x1024 + unclean Rap God | Also very bad | Cleaning is not the sole cause |
| Leo + cleaned Rap God | Good | Rap God is not globally unusable |
| RDJ low / 704-class + Rap God | Good | RDJ is not globally incompatible with Rap God |
| RDJ 1920x1088 + Rap God | Bad | Resolution/context affects this RDJ case, but is not a universal cause |
| What Makes People Attractive, How to Make Mean Women Tiptoe, and Let Them at nominal 1920x1080 / generated 1920x1088 + Rap God | Good | High resolution alone is not sufficient to cause failure |
| Hemsworth + Rap God | Bad; Chris Evans was reported average | The same audio has source-dependent outcomes |

The previous four-way trace used the same cleaned Rap God WAV while changing
source and canvas. It proved that audio transport, exact audio lock, early
editable rows, gate state, and custom residual presence were normal. It did
not compare Jude plus Rap God against Jude plus a known-good audio with the
same output-neutral instrumentation. Therefore it did not prove a specific
Jude-only tensor mechanism.

The global mask numbers do not prove a misplaced mouth mask. The trace shows
an active lower-face region, but not a mouth-landmark measurement. Since the
same Jude source works with other audios, mask weakness or source corruption
alone cannot explain the Rap God-only failure.

The corrected engineering statement is a source-audio-context interaction:
audio-only, source-only, resolution-only, and fixed coupling-parameter causes
are each insufficient. “Source-conditioned learned-mapping failure” is a
hypothesis label, not a confirmed microscopic root cause, and must not be
reported as certainty.

There is no confirmed current-baseline fix for Jude. The prior strength,
reference, gate, and Score Bias experiments did not restore word timing. No
additional inference or parameter sweep is scheduled; this ledger is the
complete documented state until the user explicitly reopens testing.

## Diagnostic test and metrics provenance

The complete test artifacts are under
runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md. The four runs
used the same cleaned Rap God PCM16 mono 32-kHz WAV, duration 4.450 s, SHA-256
2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6. The
production contract was fixed: official Ref2VA, FP16 video VAE, FP32 audio
VAE, dense attention, LipForcing, exact audio lock, 25-step
res_multistep/simple, seed 424242, audio/reference .05/.15, energy gate on,
reference steps 0..100, persistent baseline worker, and
score_bias_enabled=false.

Prompt IDs: Leo c4ffbc38-236c-4b11-95cc-f575e94943cb; Jude
149b691c-10a7-4204-90eb-076fe618b992; RDJ low
504c1eca-005b-4966-8836-60f54284233d; RDJ high
6e32c28c-7242-428b-bb20-5699a377815d. Each completed trace contained 180
attention rows, 60 block rows, 396 coupling rows, 832 frame rows, 3 mask
rows, and 26 step rows.

Early coupling metrics, in Leo/Jude/RDJ-low/RDJ-high order, were gate
.9855/.9761/.9788/.9824, masked audio RMS .9927/.9746/.9278/.9587, masked
reference RMS 3.4492/3.3331/3.2490/3.2639, and cancellation ratios
.8119/.8113/.8127/.8083. Global mask mean/active fractions were
.11234/13.44%, .09385/11.36%, .03408/4.11%, and .02979/3.58%.

Packed target-audio shares were 1.525%, .874%, .591%, and .344%. RDJ low had
27,456 target and 27,456 reference video rows; RDJ high had 65,280 target
and 32,256 reference rows. These metrics rule out missing transport, missing
audio lock, early gate blackout, and absent residual. They do not identify a
phoneme mechanism.

The four-way trace was not a same-source Jude Rap God versus good-audio A/B.
Because Jude works with Despacito/Discord and Rap God works on several other
videos, audio-only, source-only, and resolution-only explanations are all
insufficient. The evidence-level label is source-audio-context interaction;
source-conditioned learned mapping remains a hypothesis, not a confirmed
microscopic root cause. No current-baseline Jude fix is established.

## 2026-12-17 corrected high-resolution audio matrix

The three high-resolution control videos were the nominal `1920x1080` cases
**Let Them**, **What Makes People Attractive**, and **How to Make Mean Women
Tiptoe**. The production H3 graph generated them on the `1920x1088` grid after
32-pixel alignment. They must not be documented as `1504x1088`.

The operator's reviewed quality matrix is:

| Video/canvas | Rap God | Despacito | Discord |
| --- | --- | --- | --- |
| Leo `576x576` | Good | — | — |
| Jude `576x1024` | Very bad, especially at the beginning; only sparse word alignment | Good/very good | Good/very good |
| RDJ low `1248x704` | Good | Good in reviewed cases | Good in reviewed cases |
| RDJ high `1920x1088` | Bad, especially at the beginning | Good in reviewed cases | Good in reviewed cases |
| Let Them, nominal `1920x1080` / generated `1920x1088` | Good | Good/very good | Good/very good |
| What Makes People Attractive, nominal `1920x1080` / generated `1920x1088` | Good | Good/very good | Good/very good |
| How to Make Mean Women Tiptoe, nominal `1920x1080` / generated `1920x1088` | Good | Good/very good | Good/very good |

The operator described the three high-resolution Rap God, Despacito, and
Discord results as perfect/visually accepted. This is a visual verdict, not a
phoneme-level metric; the diagnostic metrics and completion provenance remain
separate.

The Rap God high-resolution artifacts are under
`runs/ref2va_vhs_three_1920x1088_rapgod_baseline_score_bias2_sequential_20261216_run2/`.
The Despacito/Discord high-resolution artifacts are under
`runs/ref2va_vhs_three_1920x1088_despacito_discord_score_bias2_sequential_20261216/`.
The latter scheduler record has five completed manifests and one submitted
case without a completion manifest; preserve the operator's visual assessment,
but do not claim the sixth case as machine-completed proof.

The final evidence-level conclusion is **source-audio-context interaction**:
Rap God works on Leo, RDJ low, and all three nominal 1920x1080/generated
1920x1088 controls, while Jude at 576x1024 and RDJ high at 1920x1088 fail on
Rap God. Jude succeeds on Despacito/Discord. Therefore audio-only, source-only,
and resolution-only explanations are insufficient. The completed diagnostic
trace rules out missing audio transport, missing exact audio lock, early gate
blackout, and absent residual, but does not identify a microscopic Jude tensor
cause or establish a fix.

## 2026-12-18 30-FPS rejection and production lock

The operator rejected the internal 30-FPS lane for production after reviewing
the completed short RDJ Iron Man + cleaned Rap God output. It used true
internal 30-FPS H3 generation with Score Bias 2 and notebook-parity AlignRestore,
but produced visible mouth/articulation artifacts and was judged unusable. The
extra frames made motion smoother without producing better audio-timed lip
movement. Do not describe this as a successful 30-FPS improvement.

The exact rejected run is
`runs/ref2va_rdj_30fps_107grid_score_bias2_alignrestore_20261218/`, prompt
`9b1e7e21-edb7-45f2-98d3-4e1aba5bc676`. Its actual downloaded output is
1920x1088, 30 FPS, 107 frames, 3.566667 s. The manifest contains a stale
`trimmed_outputs` claim of 134 frames/4.466667 s; the MP4's measured metadata
is authoritative. The full evidence and acceptance decision are recorded in
`docs/REF2VA_24FPS_PRODUCTION_AND_30FPS_REJECTION_20261218.md`.

Production remains native 24 FPS. Do not schedule or recommend another 30-FPS
H3 render unless the operator explicitly reopens the FPS question with a new
falsifiable hypothesis.

## Explicit output duration contract — 2026-12-18

The selected persistent runners accept `--duration` for a user-requested final
duration. The user duration is independent of H3's internal `17k+5` frame
grid. The runner calculates the exact 24-FPS output frame count, selects the
smallest valid H3 grid at or above it, trims the source interval before
conditioning, clones only the final source frame for internal padding, pads or
trims the supplied audio, runs H3 plus AlignRestore, and finally trims/remuxes
to the requested frame count.

The staged WAV also follows H3's rounded 40-Hz audio-latent timeline. This is
required by `MiniMaxH3ExactAudioLock`; padding the WAV to the raw video-grid
duration can otherwise exceed H3's audio timeline by a few samples.

Do not use a 124-frame minimum for this contract. Short requests use the next
valid grid and are delivered at the requested duration. The implementation is
in the root `scripts/h3_duration_contract.py` and the two persistent runners.
The verified Leo + cleaned Despacito matrix is in
`runs/ref2va_leo_despacito_nextgrid_duration_20261218_retry2/`:

```text
2s -> internal 56 frames -> final 48 frames / 2.000s
3s -> internal 73 frames -> final 72 frames / 3.000s
4s -> internal 107 frames -> final 96 frames / 4.000s
5s -> internal 124 frames -> final 120 frames / 5.000s
```
