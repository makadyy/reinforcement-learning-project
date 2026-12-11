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
- Speech recognition uses the browser recognizer. The MFCC + GMM-HMM recognizer is not built, and the mic could not be tested in the embedded browser.
- Chrome on localhost needs one click before audio can play (browser policy).
- There is no dedicated reference image for the report page, so its style is derived from the dashboard references.
- The 3D scene is denser than the reference renders.
- Vite warns about the bundle size: three.js and recharts live in their own chunks.
