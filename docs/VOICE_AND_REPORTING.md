> Historical verification note: the checks documented below were run before the 16x16 / se-1.2 migration. Re-run them after installing the repair pack; they are not evidence for the migrated build.

# OMNI Voice, Commentary & Intelligent Reporting

Branch `omnistock`. Everything here is driven by real simulation/RL data — no synthetic events, no invented numbers.

## Architecture

```
SimulationService._tick ──► EpisodeRecorder.observe()          (backend/app/services/reporting.py)
        │                          │ finish() at episode end
        │ WebSocket state/events    ▼
        ▼                    GET /api/v1/report  ──►  /report page + spoken summary
Commentator.observe()  (frontend/src/voice/commentary.ts)   real events + state changes → Utterance[]
        ▼
SpeechScheduler        (frontend/src/voice/scheduler.ts)    priority / verbosity / cooldown / dedupe / TTL / queue
        ▼
play()  (stores/omni.tsx) ──► synthesize() (voice/tts.ts, LRU) ──► POST /api/v1/ext/voice_interaction/speak
        ▼                                                          (backend/app/extensions/voice_tts.py)
one AudioContext → gain → compressor → speakers; analyser drives OMNI's mouth
```

## Voice (TTS)

- **Engine:** Windows SAPI5 driven directly over COM (`SAPI.SpVoice` → `SpFileStream`) on **one dedicated thread**. pyttsx3 is only a fallback on non-Windows systems. It deadlocked on its second `runAndWait`, so it is no longer used on Windows.
- **Identity:** one fixed voice, the first installed match of `aria, jenny, zira, hazel, susan`. On this machine that is **Microsoft Zira**.
- **Text normalisation:** for example `OMNISTOCK`→"Omni-stock", `Robot #1`→"Robot 1", `P2`→"P 2", `RL`→"R L", `45%`→"45 percent".
- **Audio polish:** leading and trailing silence is trimmed, and loudness is normalised to about −18 dBFS without clipping.
- **Latency:**
  - 0.11–0.28 s per new sentence (12 concurrent requests tested).
  - Cached phrases return instantly: a 96-entry LRU on the server and a 40-entry LRU in the browser.
- **Watchdogs:**
  - Server: a job that hangs for more than 15 s abandons its engine thread and starts a fresh one.
  - Browser: the fetch times out after 10 s, and playback is force-ended at clip length + 1.5 s, so the queue can never jam.

## Welcome greeting / autoplay

- The greeting plays **once per browser session** (`sessionStorage omnistock.greeted`). It does not repeat on re-renders or route changes.
- If the browser allows audio (`navigator.getAutoplayPolicy('audiocontext')` or prior user activation), it plays immediately. Otherwise the speech bubble shows it silently, the sidebar sound card shows "Click anywhere to hear OMNI", and the first click or key press unlocks audio and speaks it. No failed autoplay attempts are made, so no console errors.
- **Sidebar sound card:** mute, volume, and verbosity **All / Key / Critical / Off**. Settings persist in `localStorage omnistock.voice.v1`.

## Commentary prioritisation

| Priority | Examples (all from real events/state) | Cooldown per key | Max wait (TTL) |
|---|---|---|---|
| user | replies to voice/typed commands, greeting | – | 20 s |
| critical | collision, battery depleted | 10 s | 15 s |
| high | pickup, delivery, battery warning, deadline missed, blocked aisle on a robot's path, charger outage, episode summary | 15 s (summary 30 s) | 9 s (summary 25 s) |
| normal | new task, charging start, stall ≥10 steps | 25 s | 5 s |
| low | event cleared / routine progress | All mode only | 6 s |

Rules:

- **One voice at a time.** A new item interrupts the current one only if it outranks it by at least 2 levels (user over high, critical over normal).
- **Repeats are suppressed.** The same key within its cooldown, the same sentence within 90 s, or a key already in the queue is dropped.
- **Queue limit.** At most 4 items wait. When full, the oldest item of the lowest priority is dropped. Items past their TTL expire instead of being read late.
- **Keys are released when items are not spoken.** An item that expires or is dropped gives back its cooldown key, so the next real occurrence is not muted.
- **The episode summary supersedes** queued normal/high chatter. User replies clear everything else that is not user-level.
- **Default verbosity is "Key"** (critical + high). All also admits low-priority progress; Off suppresses automatic narration while direct command responses remain available.
- **History is never narrated.** Existing event history at page load is ignored; bursts of more than 8 events are treated as catch-up and skipped.
- **Debugging:** `window.__omniSpeech()` returns the scheduler log (spoken / dropped + reason / interrupted / expired).

## Intelligent report (`GET /api/v1/report`, page `/report`)

`EpisodeRecorder` records every tick of the episode.

Per robot:
- active steps, moves, waits, charge steps;
- action distribution;
- battery start, minimum and end;
  - gross battery energy consumed and energy charged, separately from net battery change;
- longest stall, collisions, overdue packages.

`build_report()` produces 12 sections:

1. Executive summary
2. Simulation overview
3. Robot performance
4. Policy activity
5. Tasks & completion
6. Obstacles & recovery
7. RL performance
8. Reward & episode statistics
9. Observations (each tagged *observation* = measured, or *conclusion* = inferred)
10. Recommendations (each with its evidence)
11. Session history (last 30 episodes)
12. Training vs evaluation, kept separate. Training curves are exploratory (ε-greedy), so they are not compared with greedy evaluation.

The summary sentence is short and is the only thing spoken automatically. The rest is available through per-section **Listen** buttons.

## Visual work

- **Animated background** (`components/AmbientBackground.tsx` + `.ambient*` CSS): colour pools, light streaks, a flowing grid and a particle canvas. It pauses while the tab is hidden and stays static under `prefers-reduced-motion`.
- **Warehouse floor** (`scenes/warehouse/Warehouse3D.tsx`): a procedural concrete texture (mottling, grain, slab seams, scuffs) with a reflective `MeshReflectorMaterial`. The 16×16 grid is brighter. Zone tints: pickups cyan, deliveries amber, chargers green.
- **Report page** follows the reference panel language: glass panels, cyan/violet accents, KPI tiles, ring gauge, recharts.

Screenshots: `docs/screenshots/01_dashboard.jpg`, `02_simulation_3d.jpg`, `04_voice_omni.jpg`, `08_report.jpg`.

## Verification done

- `tsc -b` and `vite build` pass.
- Backend: a report built from 3 real episodes was checked by script; TTS stress test passed (12 concurrent requests, all the same voice, 0.11–0.28 s).
- Scheduler unit script, checked:
  - the summary is spoken and routine chatter is superseded;
  - the critical item is spoken first;
  - duplicates are dropped;
  - no overlapping playback.
- In the browser, checked:
  - the greeting is spoken after the first click and not repeated on reload;
  - critical and high lines are spoken in order;
  - cooldown and duplicate drops show in `__omniSpeech()`;
  - the report toast appears at episode end;
  - `/report` renders with live data.

## Known limitations

- Only the SAPI voices installed on Windows (Zira, David). Neural voices such as Aria or Jenny are used automatically if installed.
- The MFCC + GMM-HMM recognizer is built (see below) but has **only been trained and evaluated on synthetic TTS audio**. The browser recognizer (big mic on the Voice page) remains as a fallback. The microphone could not be tested in the embedded browser.
- Chrome on localhost needs one click before audio can play (browser policy).
- There is no dedicated reference image for the report page, so its style is derived from the dashboard references.
- The 3D scene is denser than the reference renders.
- Vite warns about the bundle size: three.js and recharts live in their own chunks.

## MFCC + GMM-HMM voice commands (traditional ML)

Code: `backend/app/voice/` and the API `backend/app/api/voice_routes.py` (mounted at `/api/v1/voice`).
UI: `frontend/src/components/GmmHmmVoice.tsx`, rendered under the protected Voice page by `pages/VoiceWithHmm.tsx`.
Tests: `backend/tests/test_voice_hmm.py`.

**Pipeline:**
1. The browser records with `MediaRecorder` and resamples to 16 kHz mono with `OfflineAudioContext`. It encodes PCM16 WAV and posts it to the local backend only.
2. The backend trims silence with an energy endpointer and applies pre-emphasis (0.97).
3. It frames the audio in 25 ms Hamming windows with a 10 ms hop and applies 26 mel filters, log and DCT. That gives 13 MFCCs (c0 = log energy), liftered, plus deltas and delta-deltas: 39-d, per-utterance CMVN.
4. There is one **left-to-right diagonal-covariance GMM-HMM per command** (default 8 states × 3 mixtures). Each model is trained with Baum-Welch in log space, initialised by uniform segmentation + k-means. Scoring uses the forward algorithm (end-state constrained); Viterbi is also provided.
5. **Rejection:** a command is accepted only if both per-frame scores clear thresholds calibrated on the validation split:
   - the margin to the runner-up class (`margin`), and
   - the log-likelihood ratio against a 16-mixture background GMM (`llr`).

   Rejected input is never executed. OMNI replies with a clarification ("Did you mean X or Y?").
6. Accepted labels map to canonical text that runs through `app/assistant/commands.py::handle`, the same path as typed commands. `report` is read-only: it speaks the `build_report()` summary.

**Commands (17):** start, pause, resume, speed up, slow down, use Q learning / Sarsa / expected Sarsa, difficulty easy / medium / hard, online learning on / off, robot status, task progress, any alerts, episode report.

**CLI** (from `backend/`):
- `python -m app.voice.cli synth-smoke`
- `python -m app.voice.cli train [--data real|synthetic|DIR]`
- `python -m app.voice.cli eval`
- `python -m app.voice.cli recognize FILE.wav`
- `python -m app.voice.cli status`

**Artifacts:** each model is written to `backend/data/voice/models/<model_id>/` as `models.npz`, `eval_report.json`, `training_log.json` and `metadata.json`. The metadata stores a SHA-256 for every artifact, and loading refuses a model whose hashes do not match. `active.json` names the model the API serves.

### Current evidence: synthetic TTS smoke test only

There are no real recordings in the repository. The active model `gmmhmm-20261212-013429-synthetic-4fc10c` was trained on a **synthetic** set (`dataset_kind: synthetic_tts_smoke_test`) generated with the offline SAPI5 voices David and Zira.

**Data:**
- 10 pseudo-speakers = 2 voices × 5 pitch offsets.
- 3 rate/noise variants per speaker and command: clean, white noise at 20 dB, pink noise at 12 dB.
- 590 clips, plus out-of-vocabulary phrases kept for validation and test only.

**Splits:**

| Split | Pseudo-speakers |
|---|---|
| Train | 6 |
| Validation | 2: `david_p-3`, `zira_p+3` |
| Test | 2: `david_p+3`, `zira_p-3` |

**Held-out test results (102 command utterances + 40 OOV):**

| Metric | Value |
|---|---|
| Top-1 accuracy | 99.0 % |
| Rejection rate | 0 % |
| Wrong-accept rate | 1.0 % |
| OOV false-accept rate | 2.5 % |

These numbers only show that the pipeline runs end to end. They are **not** recognition accuracy on human speech. The test pseudo-speakers are the same two synthetic voices as in training, with only the pitch changed.

The synthetic WAVs live in `backend/results/voice_synthetic_smoke_test/recordings/` (git-ignored, regenerable) and not in `backend/data`. `tools/protection_manifest.py` treats every audio file under `backend/data` as a protected asset.

### Real recordings still needed to validate the bonus

**Format:** 16 kHz mono 16-bit WAV, one command per clip, at most 8 s. This is what `POST /api/v1/voice/samples` and the "Record a training sample" panel produce. Uploads are stored in `backend/data/voice/recordings/<label>/` with `manifest.json`.

**Minimum:**
- **≥ 10 distinct human speakers** (≥ 6 train / 2 validation / 2 test after the deterministic by-speaker split), with mixed gender and accents where possible.
- **≥ 5 takes per speaker per command**: 17 commands × 5 × 10 = **850 clips**.
- Recordings from the actual microphone and room used in the demo, with some takes under simulated warehouse or background noise.
- **Out-of-vocabulary takes** to measure false accepts: ≥ 10 non-command phrases × 2 takes from the validation and test speakers, recorded with the panel's "other phrase" option (label `_oov`, never trained as a class).

**After collecting:**
1. Run `python -m app.voice.cli train` (the real store is the default).
2. Report the generated `eval_report.json`: accuracy, per-class confusion matrix, rejection rate and OOV false-accept rate on held-out speakers.

Once real WAVs exist under `backend/data/voice/recordings`, `tools/protection_manifest.py verify` will report them as "new protected file appeared". Re-baseline deliberately, or exclude that folder in the tool.
