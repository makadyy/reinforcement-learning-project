# OMNISTOCK — EXACT VISUAL IMPLEMENTATION & FRONTEND TRANSFORMATION
## Principal Frontend Architect • 3D Digital-Twin Engineer • Creative Director

You are working inside the existing OMNISTOCK repository using Claude Code with direct filesystem and terminal access.

This is an implementation task, not a design discussion. Inspect the repository, modify the actual code, run the application, capture screenshots, compare against the approved designs and continue fixing the implementation until it reaches the visual acceptance criteria.

Do not stop after producing an audit or plan. Do not ask for permission between stages. Make safe, incremental changes, preserve working functionality, and report any genuine blocker precisely.

---

# 1. THE VISUAL ZIP IS THE APPROVED FRONTEND SPECIFICATION

The user supplies `OMNISTOCK_VISUAL_REFERENCES.zip`. It contains approved screen designs and screenshots of the current implementation.

Expected archive location:

`design/OMNISTOCK_VISUAL_REFERENCES.zip`

If it is in the repository root instead, use that location. If the archive is missing, do not pretend to have inspected it; report the exact missing file and ask for it to be placed in the expected location. Do not proceed with a generic redesign in its absence.

Extract it to:

`design/OMNISTOCK_VISUAL_REFERENCES/`

On Windows PowerShell, an appropriate extraction command is:

```powershell
New-Item -ItemType Directory -Force .\design\OMNISTOCK_VISUAL_REFERENCES | Out-Null
Expand-Archive -LiteralPath .\design\OMNISTOCK_VISUAL_REFERENCES.zip -DestinationPath .\design\OMNISTOCK_VISUAL_REFERENCES -Force
```

Read these files before editing:

- `README_FOR_CLAUDE_CODE.md`
- `07_VISUAL_IMPLEMENTATION_DIRECTIVE.md`
- all six approved design images
- both current baseline screenshots

You must actually open/inspect each image. Do not rely only on filenames or this prompt's descriptions.

## Critical interpretation

The approved images are **not merely inspiration**. They are the user's chosen frontend designs and the visual source of truth. Implement the frontend so that each corresponding route looks as close as reasonably possible to its approved image: same overall composition, placement of major components, relative sizes, page density, color system, visual hierarchy, navigation, panels, robot appearance and interaction layout.

Do not creatively redesign the screens into a different dashboard. Do not simplify them into a generic admin template. Do not replace the intended composition with your personal preferred layout.

However, do not use the PNG itself as a page background, static screenshot, fake clickable mockup or image overlay. The approved screen must be reconstructed as real software: DOM components, CSS layout, actual charts, actual controls and actual Three.js scene objects. The goal is a faithful, functioning implementation of the pictured frontend, not a website that displays a picture.

The reference images contain illustrative numbers and sometimes imperfect generated text. Reproduce the visual treatment and layout, but never copy illustrative numbers as real metrics. Real values must come from the backend; unknown values must appear as `—`, `N/A` or an explicit empty state.

---

# 2. REQUIRED SOURCE DOCUMENTS AND SAFETY BOUNDARIES

Before modifying the frontend, inspect:

- `docs/PROJECT_SPEC.md`
- `docs/ARCHITECTURE.md`
- `docs/API_CONTRACT.md`
- `docs/DATA_MODELS.md`
- `docs/INTEGRATION_GUIDE.md`
- `docs/EXPERIMENT_PROTOCOL.md`, if present

Inspect the actual current frontend, package manifest, routes, state management, WebSocket client, 3D scene, model components and styles.

Preserve the backend and its public contracts. Do not rewrite RL algorithms, environment transitions, rewards, metrics, robot positions or API schemas to achieve a visual effect.

Python is the single source of truth for:
- robot position and orientation;
- battery and task state;
- obstacles and station state;
- chosen actions and decisions;
- rewards, episode steps and success rate;
- simulation status and domain events.

The frontend may interpolate confirmed snapshots for smooth rendering, but it must never fabricate simulation transitions or data.

Keep the dedicated standalone 2D simulation route. It is an academic requirement, not an optional minimap. It must work even when WebGL is unavailable.

---

# 3. IMAGE-TO-ROUTE IMPLEMENTATION MAP

Use the archive images as follows:

| Image | Actual frontend deliverable | Priority |
|---|---|---|
| `00_full_design_board.png` | Global design system and cross-page consistency | Global |
| `01_dashboard_overview.png` | Dashboard screen, KPI cards, warehouse preview, OMNI presence, fleet/event summaries | High |
| `02_simulation_3d.png` | Dedicated immersive 3D simulation screen | Highest |
| `03_simulation_2d.png` | Full-size standalone 2D warehouse simulator | Required |
| `04_omni_voice_assistant.png` | Actual OMNI avatar, assistant UI, speech bubble, microphone and voice interaction states | High |
| `05_training_analytics.png` | Training and analytics views with real chart components | High |
| `06_robot_model_visual.png` | Shared robot geometry, proportions, materials, colors and lighting | Highest for robot modeling |
| `08_current_simulation_baseline.webp` | Identify deficiencies in the current simulation only | Baseline, not target |
| `09_current_dashboard_baseline.webp` | Identify deficiencies in the current dashboard only | Baseline, not target |

Use the actual route names already present in the project if they differ, but preserve the mapping and do not break existing links.

---

# 4. VISUAL FIDELITY REQUIREMENTS — DO NOT APPROXIMATE LOOSELY

For each target image, identify:
1. page frame and navigation width;
2. header height and top status arrangement;
3. major content regions and their relative proportions;
4. card/panel positions and hierarchy;
5. viewport size and camera angle;
6. font scale and text hierarchy;
7. border radii, line weights, glow intensity and shadows;
8. colors and semantic status colors;
9. spacing, alignment and visual density;
10. robot/avatar size and placement;
11. charts, minimap, event list and control grouping.

Then reproduce these details in the actual components.

At the 1600x900 desktop target, the layout should be visually close to the corresponding image. Use a side-by-side screenshot review. Fix obvious deviations such as a 3D viewport that is too small, missing panels, incorrect proportions, misplaced OMNI, generic cards, weak typography, clipped labels or excessive empty space.

Responsive behavior is also required, but desktop fidelity at 1600x900 is the first visual acceptance target.

Do not add large components that are not in the target composition unless required by the real product or academic specification. When necessary, integrate them without breaking the visual hierarchy.

---

# 5. DESIGN SYSTEM

Use the approved neon-futuristic industrial visual language consistently:

- deep midnight/navy/near-black surfaces;
- electric cyan and blue as primary highlights;
- violet and magenta as secondary accents;
- green for healthy/success states;
- amber for caution;
- red/pink for critical warnings;
- layered translucent panels;
- controlled glass effects;
- fine illuminated borders;
- precise typography and spacing;
- restrained background particles and light effects.

Suggested starting tokens (adjust to the visual images):

```css
--bg: #040713;
--bg-deep: #08112A;
--panel: #101B35;
--panel-raised: #17264A;
--cyan: #18E7FF;
--blue: #3478FF;
--violet: #9560FF;
--magenta: #EE4DDB;
--green: #28E8A1;
--amber: #FFB648;
--danger: #FF4D70;
```

Create reusable design tokens and components. Do not apply a random glow effect to every element. Match the hierarchy and glow restraint visible in the approved images.

---

# 6. IMPLEMENT THE 3D SIMULATION SCREEN FIRST

`02_simulation_3d.png` is the primary target and must be implemented first.

The central warehouse view must dominate the screen. The reference composition uses a large central 3D scene supported by compact side HUD panels, top status indicators and lower timeline/event information. Match that visual arrangement closely.

## Real warehouse scene

Build a genuine Three.js / React Three Fiber environment, not a static image and not a black grid with orange blocks.

Required visible details:
- warehouse floor with material variation and aisle markings;
- industrial storage racks with vertical posts, horizontal beams and multiple shelf levels;
- varied packages, cartons and pallets;
- structural columns and ceiling lighting where practical;
- pickup stations P1–P3;
- delivery stations D1–D3;
- charging stations C1–C2;
- static and dynamic obstacles represented from actual backend state;
- restrained reflections and emissive station markers;
- readable navigation grid without overpowering the floor.

Use procedural geometry and locally available assets. Reuse geometries/materials and instance repeated shelf/package elements. Avoid broken external asset URLs and giant downloads.

## Two autonomous robots

Implement two visually distinct AMR models using `06_robot_model_visual.png` as the model target.

Each should have a designed chassis, wheel housings, visible rotating wheels, front/rear light assemblies, sensor/LiDAR detail, top status indicator, loading platform and package-carrying representation. Do not use plain cubes/cylinders as the complete robot.

Robot 1 should carry the cyan/blue identity; Robot 2 should carry the violet/magenta identity. Match the proportions and industrial/futuristic style of the approved image.

## Robot animation states

Implement purposeful state-driven animations:
- idle: subtle chassis idle and status-light breathing;
- moving: translate toward confirmed backend coordinates, rotate wheels based on distance;
- turning: smooth heading rotation;
- pickup: show a package loading/attachment response only after the pickup event/state is confirmed;
- delivery: show package unload/disappearance only after delivery is confirmed;
- charging: visual energy effect while backend status is charging;
- blocked/warning: state indicator and restrained warning feedback;
- success: brief success animation after a real completion event.

Use Three.js frame updates/refs or a proper animation system. Do not remount the robot model every React render.

## Snapshot-driven motion

Map backend grid coordinates using the exact coordinate convention in `DATA_MODELS.md`. On each confirmed snapshot, interpolate smoothly from the previous confirmed pose to the new pose. Handle multiple snapshots, stale sequences, state-version changes, pause, reset and WebSocket reconnection. Stop interpolation at the confirmed destination.

Show actual backend-provided routes if available; otherwise show only confirmed movement history. Never draw a speculative route and label it as the RL policy's route.

## Camera and interaction

Match the target image's high, cinematic isometric view while preserving depth. Add orbit, zoom, pan, reset-camera, top-down and selected-robot focus controls. Do not unexpectedly take camera control away from a user who is manually orbiting.

## 3D screen HUD

Recreate the target composition with:
- system/simulation status at the top;
- large 3D warehouse viewport in the center;
- simulation controls in a compact left-side panel or the position shown by the target;
- warehouse mini-map and fleet status on the right;
- selected robot inspector;
- current task/target information;
- lower simulation timeline and recent events.

Panels must not obscure the warehouse scene more than the target design does.

---

# 7. OMNI MUST BE A REAL ANIMATED 3D COMPANION

Use `04_omni_voice_assistant.png` as the exact visual direction for character presence, scale, design language and assistant UI.

OMNI must be an actual 3D model/component, not an emoji, flat icon, static picture or CSS-only mascot.

Create a memorable white/metallic and deep-navy robot with cyan expressive eyes, articulated arms, friendly proportions, a recognizable head and OMNISTOCK identity. Use a suitable local GLB/GLTF asset if available and licensed; otherwise model it with carefully composed geometry and articulated parts. Do not settle for a tiny floating head unless the actual target image shows that scale for the selected component.

Required states:
- IDLE;
- GREETING;
- LISTENING;
- THINKING;
- SPEAKING;
- EXPLAINING;
- WARNING;
- CELEBRATING.

Required motion:
- blinking and eye expressions;
- head tilt and tracking;
- breathing-like idle motion;
- wave greeting;
- hand/arm gestures;
- speaking/mouth motion synchronized with actual TTS playback;
- contextual warning and celebration gestures.

Use the real offline TTS/voice integration defined by the API contract. Browser autoplay may be blocked: provide a user-initiated Enable Audio action and never claim audio played if it did not.

OMNI can explain the interface and guide onboarding, but do not pretend an LLM exists if there is no such backend. Use the actual supported local help/intent capability.

All reactions to deliveries, battery warnings, obstacle detections and training completion must be triggered by real backend events and deduplicated.

---

# 8. DASHBOARD, 2D, TRAINING AND ANALYTICS MUST MATCH THEIR OWN IMAGES

## Dashboard — `01_dashboard_overview.png`

Recreate the page composition: sidebar, top status, KPI row, live warehouse preview, OMNI area, fleet/status summaries, training progress and event feed. The page must feel like the same product as the 3D simulation screen, not a separate theme.

## 2D Simulation — `03_simulation_2d.png`

Implement a full-size standalone 2D page. It must render the actual 12x12 environment and show shelves, stations, packages, robots, dynamic obstacles, targets and path history from the same backend snapshots. Include real controls and the required Total Reward, Number of Steps and Success Rate. It must work without WebGL.

## Training and Analytics — `05_training_analytics.png`

Recreate the chart/panel layout with real chart components. Support actual Q-Learning, SARSA, Expected SARSA and Ensemble results where available. Separate training, evaluation and live-session metrics. Do not manufacture example curves or percentages in production.

## Robot model — `06_robot_model_visual.png`

Use it as the model-quality target across both the simulation page and fleet/robot inspector views. Keep the robot identity consistent wherever it appears.

---

# 9. ANIMATION QUALITY IS A REQUIRED PART OF THE DESIGN

Implement a coherent motion system using Motion for React UI transitions and Three.js animation for scene objects.

UI motion:
- staggered page entrance;
- panel transitions;
- navigation active-state movement;
- button press/hover response;
- animated numbers when real values change;
- chart entrance/drawing;
- live event highlighting;
- assistant speech-bubble entrance;
- subtle ambient light/particle motion.

3D motion:
- robot movement and turning;
- rotating wheels;
- station beacon pulses;
- charging energy effect;
- path glow progression along confirmed routes/history;
- moving obstacles/forklifts from backend updates;
- OMNI expressions and gestures.

Animation must communicate state. Do not add random movement just to make the screen appear active. Respect `prefers-reduced-motion`.

---

# 10. BACKEND INTEGRATION AND HONEST DATA

Use the exact API and WebSocket contract. Preserve sequence handling, `session_id`, `state_version`, event deduplication, reconnect backoff, stale-data indication and generated API types where provided.

All real metrics must come from the correct backend source. `null` means unavailable, not zero. Show `—` or an explicit empty state.

If the backend is unavailable during frontend development, use development-only fixtures with a persistent visible `DEMO FIXTURE` banner. Ensure fixtures cannot appear in production builds and are not reported as actual results.

Every button must have real behavior. A control should wait for backend confirmation and handle errors correctly. No fake Start/Pause/Reset controls.

Do not create a second client-side simulation or independently update authoritative robot state.

---

# 11. PERFORMANCE AND STABILITY

Target a mid-range Windows laptop and a 1080p desktop viewport.

- cap device pixel ratio;
- reuse geometry and materials;
- instance repeated shelf/package meshes;
- limit dynamic shadows and expensive post-processing;
- lazy-load heavy 3D routes if appropriate;
- avoid unnecessary React renders;
- clean up geometries, materials, listeners and audio resources;
- avoid duplicate WebSocket connections;
- keep the 2D simulator functional if WebGL fails;
- provide a graceful loading state while the 3D scene initializes.

Do not sacrifice the approved composition for performance; optimize scene implementation first.

---

# 12. REQUIRED EXECUTION WORKFLOW

## Stage A — Extract and inspect

1. Locate and extract the ZIP.
2. Open all target images and both baseline screenshots.
3. Inspect all frontend routes/components and project documentation.
4. Run the current application and capture baseline screenshots.
5. Write a concise audit to `docs/FRONTEND_VISUAL_AUDIT.md`, identifying the exact visual gaps.

## Stage B — Rebuild the highest-priority page

Implement `/simulation/3d` to match `02_simulation_3d.png` closely. Complete the warehouse scene, models, camera, HUD panels and snapshot-driven animations before spending time on decorative details elsewhere.

## Stage C — Build shared 3D/animation systems

Implement shared robot model, OMNI model, animation state machines, motion helpers and common HUD components. Avoid duplicated implementations.

## Stage D — Rebuild remaining pages

Implement dashboard, standalone 2D, OMNI/voice and training/analytics according to their respective target images.

## Stage E — Visual comparison and refinement

Run the application at 1600x900. Capture screenshots for every implemented route. Compare each actual screenshot against its corresponding approved PNG side-by-side. Identify and fix the five largest visual mismatches per page, then repeat until the page is acceptably close.

## Stage F — Technical verification

Run the available project checks, including as applicable:

```powershell
npm run typecheck
npm run build
npm run check:api
```

Run existing tests and browser tests if Playwright is installed/available. Test Start, Pause, Resume, Reset, step/speed, robot selection, camera controls, 2D/3D navigation and connection-loss recovery where the backend permits.

Do not claim tests passed unless actually run. If a script does not exist, report that rather than silently skipping or inventing a result.

---

# 13. DEFINITION OF DONE

The transformation is complete only when:

1. The 3D simulation page visibly matches `02_simulation_3d.png` in composition and visual hierarchy.
2. The warehouse is a real, detailed 3D scene, not a grid of primitive blocks.
3. Both AMR robots have distinct, detailed models matching `06_robot_model_visual.png`.
4. Robot translation, heading and wheel animation track confirmed backend snapshots.
5. OMNI is a real 3D avatar with the specified states and real TTS integration.
6. The dashboard matches `01_dashboard_overview.png` in overall layout and component hierarchy.
7. The standalone 2D simulator matches `03_simulation_2d.png` and satisfies the academic GUI requirement.
8. Training/analytics match `05_training_analytics.png` and use actual backend results.
9. The interface has meaningful UI and scene animations, not only glowing borders.
10. There are no fake metrics, fake events, fake robot paths or placeholder controls.
11. Typecheck/build/tests have been executed and their real outcomes are reported.
12. Actual screenshots from the running application are saved and included in the delivery report.

Create:

`docs/FRONTEND_TRANSFORMATION_REPORT.md`

The report must include:
- files inspected, created and modified;
- per-page visual comparison summary;
- robot and OMNI animation states implemented;
- actual backend endpoints/events integrated;
- screenshots and their file paths;
- build/typecheck/test commands and real outcomes;
- known gaps and blocked integration requirements.

FINAL DIRECTIVE:

The user is not asking for a dashboard inspired by these images. The user has selected these exact images as the frontend design to be implemented. Translate the approved screens into a real, interactive, animated application with the closest practical visual fidelity. Do not replace them with a different design, and do not use static screenshots as the application itself.
