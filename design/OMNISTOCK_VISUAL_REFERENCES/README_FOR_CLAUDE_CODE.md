# OMNISTOCK — Approved Frontend Design Specification

This archive contains the approved screen designs and current implementation screenshots for the OMNISTOCK frontend transformation.

## Important interpretation

The PNG design screens are the **authoritative visual specification for the actual frontend**. They are not loose inspiration. Implement the screens with high visual fidelity: preserve their page composition, panel placement, relative proportions, visual hierarchy, colors, density, navigation structure, robot appearance, HUD treatment and interaction layout.

At the same time, do not display the PNG screenshots as page backgrounds or as a static website. Translate the approved designs into real React components, CSS/layout, Three.js geometry, actual 3D models and functional controls. The finished application should look as close as practical to the approved screens while remaining responsive, accessible and connected to the real backend.

## Files and their role

| File | Role | Target route / component |
|---|---|---|
| `00_full_design_board.png` | Global design system and cross-page consistency | Whole application |
| `01_dashboard_overview.png` | Approved dashboard screen | `/dashboard` |
| `02_simulation_3d.png` | Approved immersive 3D simulation screen; highest priority | `/simulation/3d` or existing equivalent |
| `03_simulation_2d.png` | Approved standalone 2D academic simulator | `/2d` |
| `04_omni_voice_assistant.png` | Approved OMNI character, voice and assistant experience | Shared assistant + `/voice` |
| `05_training_analytics.png` | Approved training and analytics screen | `/training` and `/analytics` |
| `06_robot_model_visual.png` | Robot geometry, proportions, materials and lighting target | Shared 3D robot model |
| `07_VISUAL_IMPLEMENTATION_DIRECTIVE.md` | Short implementation priorities | All pages |
| `08_current_simulation_baseline.webp` | Current application screenshot; use only to identify what must improve | Baseline only |
| `09_current_dashboard_baseline.webp` | Current application screenshot; use only to identify what must improve | Baseline only |

## Mandatory implementation rules

1. Treat each approved PNG as the visual acceptance target for its corresponding page/component. Do not loosely reinterpret, simplify, or replace the layout with a generic dashboard.
2. Match composition and visual hierarchy closely: navigation, major panels, viewport sizing, panel positions, spacing, color, typography scale, visual density and component grouping.
3. Rebuild the designs from real UI components and actual 3D content. Never use an entire reference PNG as a page background, screenshot overlay or fake interface.
4. The 3D warehouse must be a real Three.js / React Three Fiber scene. Robot models, shelving, packages, lighting, camera and effects must be actual scene objects.
5. The 2D simulator must remain a full-size standalone page and must work without WebGL.
6. Python remains the source of truth for robot positions, battery, actions, rewards, environment state, metrics and events.
7. Animate robot movement only between confirmed backend snapshots. Do not invent movement, routes, metrics or events.
8. OMNI must be a real 3D avatar with purposeful states: idle, greeting, listening, thinking, speaking, explaining, warning and celebrating. Connect actual offline TTS and handle browser autoplay restrictions.
9. Use procedural or locally available licensed 3D assets. Avoid broken remote URLs and excessive downloads.
10. Optimize for a mid-range Windows laptop: reuse geometry/materials, instance repeated objects, limit shadows/post-processing, cap pixel ratio and clean up resources.
11. All displayed metrics must come from the backend. Numbers visible in the design images are visual placeholders only. Show an em dash/empty state when real data is unavailable.
12. Preserve the existing backend, routes, API contract, RL logic and academic requirements.
13. Validate visually with actual running-application screenshots at 1600x900 and compare them side-by-side with the corresponding approved PNGs. Fix substantial mismatches before delivery.

Read `FRONTEND_VISUAL_EXECUTION_PROMPT.md` for the complete implementation task.
