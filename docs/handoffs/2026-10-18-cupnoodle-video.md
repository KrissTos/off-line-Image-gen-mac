# Handoff 2026-10-18: "REAL FILTH" Cup Noodle spot (3 short LTX clips) + model defaults

Read first in the new session: this file, then the vault playbook `~/Cris_Vault/07-Tanks/flux-image-gen.md` section "klein edit playbook (Cup Noodle filth spot ...)" (all findings, one line each). Memory rules are auto-loaded from `~/.claude/projects/-Users-cris-Projects-off-line-Image-gen-mac/memory/`.

## Goal
A short 16:9 (832x480, LTX) parody commercial for an instant-noodle cup labelled REAL FILTH: grey-green filthy sludge, foil lid, dirty wooden spoon, grimy hands, greasy 1960s kitchen counter with green tiles, harsh flash. Three shots, cut in this order:
1. Two hands open the cup (peel the foil lid), cup on the counter.
2. Spoon enters the cup and STIRS the sludge.
3. Spoon lifts a dripping clump of noodles (this clip is done and liked: keep it).
Afterwards the clips must be upscaled (see TODO "Upscale generated videos"; not built).

## Decisions made by the user (do not re-ask)
- Defaults follow the model cards: klein 4B/9B = 4 steps, Z-Image Turbo = 9 steps, LTX slider ignored (25). Done, committed (`b71928a`, `d6ac794`), `frontend/src/modelDefaults.ts` + test. Server default for raw API calls without steps is still 20 (offered model-aware fix, not asked for).
- Z-Image Turbo (quantized, txt2img only, no refs) is far more realistic than klein edits: it is the still generator for this project. klein masked passes stay for repairing a fixed image only.
- Generate in the background always (chat stays free). Default route = the `/generate` runner (`~/.claude/skills/generate/lib/local_run.py`, outputs in `/Users/cris/Projects/ai-generate/generations/`), ALWAYS with `NO_AUTO_PUBLISH=1` (it auto-publishes to the gallery site otherwise; some klein A/B images were published before I knew: removal from the site not checked). UI (agent-browser, or claude-in-chrome for the mask editor) only when a step needs it.
- Log every new generation finding into the vault playbook as it happens, and update the `/generate` skill (`~/.agents/skills/generate/models/local-offline.md`) if call conventions change.
- Caveman/terse replies are a hook, not a decision: just be concise.

## Current assets (all in `/Users/cris/Projects/ai-generate/generations/`, prefix `cupnoodle_`)
- Shot 3 (KEEP): `ltx-404_20261018.mp4` (start frame `zdirty-seed404`, 832x480, 121 frames, 24 fps). Label stays sharp; spoon lifts a stretching noodle clump; flaws: hand drifts out of frame late, two dark blobs in the clump look like eyes, camera tilts instead of pushing in.
- Shot 1 candidates: `ltx-open-seed515/516_20261018.mp4` (start frame `prequel2-seed515`, cup on the right third, arms from the right). USER VERDICT: the lid opening is "a mess" -> REJECTED. Redo. (Frames showed: LTX ignored "slide cup to the centre"; interior of the opened cup stays empty white; foil looked like a flat metal bowl on 515.)
- Shot 2 candidates: `ltx-stir-seed524/525_20261018.mp4` (start frame `stir-seed524`). Verdict by me: label perfect for 4 s, first 0.8 s good, but BOTH seeds scoop noodles up and out instead of stirring, hand/spoon drift out of frame by the end, sludge turns into pale noodles. NOT yet shown/judged by the user: ask.
- Best Z-Image stills: `zdirty-seed404` (shot-3 start), `stir-seed524/525/522` (open cup + dirty cracked spoon + hand, label REAL FILTH big, lid folded back; very good), `prequel2-seed515` (sealed cup, cup right), `prequel-seed503` (sealed lid, both hands, cup centre).
- Soup reference frames (old klein era) in `~/Downloads/Claude AI/Assets/filth-soup-ref/` (README inside). Scratch scripts were in the old session scratchpad (gone): recipe below.

## Working recipes
Z-Image still prompt that worked (9 steps, 832x480, 6 seeds ~25 s each, pick one): open noodle cup standing on a greasy stained kitchen counter, aluminium foil lid folded back, thick grey-green sludge with limp noodles, grimy hand with dirty nails holding a big dark cracked wooden spoon just above the sludge, coming in from the right, red and white label reading REAL FILTH (whole label visible), sickly green tiled wall, harsh flash, camera slightly pulled back.
Runner call (zsh script run with `run_in_background`; prompt via `jq -n --rawfile p prompt.txt '{prompt:$p,width:832,height:480,...}' > args.json`):
```
export NO_AUTO_PUBLISH=1; cd ~/Projects/off-line-Image-gen-mac
~/.claude/skills/generate/lib/local_run.py --model zimage --start --args args.json --out ~/Projects/ai-generate/generations/NAME.png        # still
~/.claude/skills/generate/lib/local_run.py --model ltx --start --args args.json --ref generations/refs/START.png --out .../NAME.mp4   # clip: args num_frames:97 or 121, fps:24, seed
```
LTX clip = ~2.2-2.6 min (97-121 frames). Check clips with `ffmpeg -ss T -i clip.mp4 -frames:v 1 f.png` at 0/0.8/1.6/2.4/3.2/3.9 s and a PIL contact sheet; `open` files in Preview/QuickTime so the user sees them.
LTX behaviour learned: obeys simple motions (hands pinching a lid) but ignores spatial moves ("slide to the centre"), tends to LIFT the spoon with a noodle clump instead of stirring, drifts hands/spoon out of frame after ~3 s, never invents contents (opened cup interior stays empty/white unless the start frame shows them). Label text survives if the camera is fixed.

## Next steps (suggested order)
1. Ask the user to look at the two stir clips (already opened in QuickTime) and say what they want.
2. Shot 1 redo: new start frame where the lid is ALREADY half-peeled / cup open with the interior visible (reuse a `stir` still style without the spoon, or `prequel-seed506`-like), animate a smaller motion (hand folds the foil back), 49-73 frames, fixed camera; or skip the opening clip and cut straight from a still.
3. Shot 2: make stirring explicit and constrained (short clip 49-73 frames; "the spoon bowl stays under the surface and moves in a small circle"; try the spoon already submerged as the start frame, e.g. `stir-seed525`/`522`); try 3-4 seeds; possibly keep only the first ~1-2 s.
4. Match shot 3 to the others: its counter is lighter/greyer than the `stir`/`prequel` stills; consider re-making shot 3 from a `stir` still, or colour-grade at the edit.
5. Upscale (TODO item): plan = ffmpeg frames -> app `upscale_image` (4x-UltraSharp installed in `upscale_models/`) -> resize (832x480 -> 1920x1080) -> ffmpeg mp4 + light de-flicker; test on a 2 s segment first; cloud upscalers cost money per clip (needs explicit OK). Cup/label are small in frame, so upscaling matters.
6. Edit the three clips together (ffmpeg concat) once chosen; delete losing test files (to Trash) only after the user agrees.

## Repo / system state
- Branch main; last commits `d6ac794`, `b71928a` (defaults + docs). Uncommitted: `docs/TODO.md` (upscale-videos item) and this handoff: commit both.
- App server runs on :7860 (PID changes: the runner `--start` relaunches it; it auto-exits ~60 s after the last browser ping). New defaults are live (verified: klein 4, Z-Image 9, LTX 25 after a page reload).
- Z-Image steps decision: 9 kept after a 4-vs-9 A/B (9 slightly crisper, ~2x time).
- Old klein tries were trashed (recoverable from Trash). The user's first "fetid cup" run folder was already gone before I touched anything (not my deletion).
- Open question for the user: the soup reference folder holds klein-era frames; swap to Z-Image ones?
