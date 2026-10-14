# Handoff: blockout tool (place posed grey silhouettes on a photo) inside the offline app

Start a session in this folder. Brainstorming was begun in `~/Projects/ai-generate` and stopped at the decisions below; resume it here (skill `superpowers:brainstorming`, path = architectural: spec, then plan). Do not start coding before the spec is approved.

## Why
Adding people to a photo at the right size is a recurring `/generate` job. Klein picks its own scale, so the size and pose come from a grey blockout drawn first. Today the blockout is a Python library (`~/Projects/ai-generate/tools/people-scale/`, read its README: recipe + lessons) driven by a hand-written per-photo script, and the user can only approve or reject the layout. Wanted: a tool in this app where the user lays the silhouettes out by hand with the calibrated scale applied automatically, and the `/generate` skill can ask for it on demand.

## Decisions already made (with the user, 2026-10-14)
- **Universal, not Gatsby.** No headdresses (cage / lamp). Any photo, any people.
- **Horizon is calculated by code and suggested**; the user can drag the line to correct it. How to calculate it is open (below).
- **The user resizes / drags a silhouette to put a person near or far.** Height must stay consistent with the horizon model (`height_px = (feet_y - horizon_y) * person_m / camera_m`).
- **Per silhouette: male or female** (`kind` m/f; the shape steers the model's gender, see README), and a **pose**.
- **Pose = presets + joint handles, layered.** A strip of named presets (the 10 in `POSES`: stand, hip_r, hip_l, glass, wave, walk, lean, fan, head_hands, pockets); click one to apply it. Select a person and drag a few handles (elbows, hands, knees, feet, lean, head tilt) to adjust; a custom pose can be saved as a preset. The existing drawing code already is a skeleton: a pose is `arms=((upper, lower) x2)`, `legs=((thigh, shin) x2)`, `lean`, `tilt` in degrees, so handles just edit those angles.
- **Seated people: not in v1** (nobody has a design for it yet). Standing and walking only. Park it as a later item; it needs a hip-height / chair parameter instead of "the lowest leg reaches the ground".
- **Lives in this app** (FastAPI `app.py`/`server.py` + `frontend/`), Chrome only. The `/generate` skill (`~/.claude/skills/generate/lib/local_run.py` talks to this app's API) must be able to open it on demand for a given photo and get the result back.

## Output the tool must produce (what the klein run and the check need)
- The blockout picture of the work crop (grey silhouettes + ground shadows) as the image to edit, and the same for the full photo.
- `placements.json`: per person `x`, `feet_y`, `height_px`, `kind`, `pose` (joint angles if custom), plus the horizon and `camera_m`. This feeds `figure_prep` (one person at a time, the validated route) and `check_result` (head-top error).
- Crop box for the model (about 1280x784, see README cost budget).

## Open questions for the brainstorm
1. **Horizon suggestion method.** The library only has `vanishing_point(line_a, line_b)` (needs two lines the user drew) and `PersonScale.from_reference` (needs a real person's feet and head). Options: detect existing people with the SegFormer mask (`person_mask`) and calibrate from them; detect ground-edge lines; fall back to a default (e.g. 45 percent of the height). Pick one, keep the drag-to-correct.
2. **Size vs feet row.** In calibrated mode the size is slaved to the feet row. Does the resize handle move the feet row (near/far), or is there a separate size override (a child, a tall person)? Decide.
3. **Where the silhouette is drawn.** Live dragging wants a canvas in the frontend (JS port of `_figure` with the same angles); the export must match the Python drawing. One source of truth: either port once and test parity against `people_scale.py`, or render through a backend endpoint on export and draw cheap stick/blob previews live. Recommendation to weigh: JS canvas for live, Python for export, a parity test.
4. **How the library gets here.** Move or vendor `people_scale.py` into this app (`core/`?), and keep `~/Projects/ai-generate/tools/people-scale/` pointing at it, so there is one copy. The Gatsby job scripts stay in ai-generate.
5. **Skill hand-off.** What `/generate` calls (an endpoint that registers a photo and returns a URL to open, then polls or reads `placements.json`), and what it does with the result (the per-person klein loop is documented in the README and `jobs/gatsby_figures.py`).

## Constraints
- Follow this repo's `CLAUDE.md` (base stays slot #1, refs #2+ native size; the klein token budget in the other handoff `2026-10-14-klein-ref-cost-and-silent-fallback.md` limits crops and refs).
- No spend: the blockout tool is local and free. Image generation stays a separate, confirmed step.
- Reuse `people_scale.py` (drawing + calibration), do not rewrite it.
- Brainstorming outcome goes in `docs/superpowers/specs/YYYY-MM-DD-blockout-tool-design.md` here.
