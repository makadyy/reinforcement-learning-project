# Frontend Visual Audit (before transformation)

Baseline: `design/OMNISTOCK_VISUAL_REFERENCES/08_current_simulation_baseline.webp`, `09_current_dashboard_baseline.webp`.
Target: approved images `01`–`06` in the same folder.

| Area | Baseline (08/09) | Approved design | Gap |
|---|---|---|---|
| Overall shell | Generic dark dashboard, flat cards | Neon-framed panels, glowing borders, 226px sidebar with logo cube + env-mode switch | Rebuild shell + design tokens |
| 3D Simulation (02) | Small viewport, plain grid with orange blocks, primitive robots | Full-height warehouse twin: blue racks/orange beams, pallets, reflective floor, hex stations, glowing AMRs, trails, tool rail, playback bar, mini-map, robot inspector, events | Highest-priority rewrite |
| Robot model (06) | Box/cylinder primitives | White-shell AMR, dark base, cyan light strip, wheels w/ glowing hubs, LiDAR, beacon, package on top | New shared `RobotModel` |
| Dashboard (01) | Charts + text, no hero | OMNI avatar left, speech bubble, KPI cards over a 3D warehouse hero, training/events/CTA row, fleet cards, algorithm bars | Rebuild page |
| 2D view (03) | Basic cell grid | Crate shelves, hex P/D/C badges, robot glyphs, metrics column, controls, event log w/ legend | Rebuild as SVG, no WebGL |
| OMNI / Voice (04) | Flat icon, no audio | Articulated 3D robot, state-driven poses, mic, speech bubble | New `OmniModel` + offline TTS |
| Analytics (05) | Plain lines | Glowing trend charts w/ value badges, tabs, colored algorithm bars | Restyle charts |
| Data honesty | Some placeholders | "—" when unknown, backend is source of truth | Enforced everywhere |
