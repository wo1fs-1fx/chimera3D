# Mixxer camera-animation system: research notes for porting into Chimera3D

Research only: nothing in the cloned repos was changed. The source is Mixxer v56 (commit `d4673bf`, "Mixxer v56: three
new loops on the About page"), cloned read-only at `/Volumes/Extreme SSD/Chimera3D_SSD/refs/Mixxer`. Paths below are
relative to `src/mixxer/` unless they start with `tests/`, `README.md` or `LICENSE`. Line numbers are for that commit.
Code excerpts are verbatim. Numbers marked "(computed)" were produced by running the vendored engine in plain Python on
a scratch copy. The repo itself was not imported, so it got no `__pycache__` and no `._*` files.

Contents

0. Executive summary (decision-relevant)
1. Source map
2. (a) Preset families and every preset (high motion marked)
3. (d) Timing input: beats, bars, sections, onsets, and how Mixxer detects them
4. (b) Core math of the BPM-camera engine (shared by all 35 presets)
5. (b) The 21 patterns, one by one, with per-preset overrides
6. (b) Eduard cameras: cut plan, the 14 moves, camera shake
7. (b) Machine Shot kit math worth porting: whip-cut C-shots, lens punch and push accents, easing presets, retime-to-bars
8. (b) Drum Cam: onset-driven cut rules
9. (b) Mixxer's own orbit rig (audio-reactive drivers) and the orbit presets
10. (b) Kinetic simple camera moves and handheld noise
11. (b) Arrangement-level cut rules (Auto Shots)
12. (c) Data representations
13. (c) How Mixxer writes the camera into Blender (keyframes, quaternions, markers, motion blur, fisheye)
14. Verification data and sample values
15. Recommendations for Chimera3D
16. License
- Appendix A: all 369 Machine Shots (code, title, description, motion rating)

---

## 0. Executive summary (decision-relevant)

1. Mixxer has six camera systems. Two of them are pure math and can be ported directly. The rest depend on Blender.

   | System | Where | Count | Pure Python? | Musical timing |
   |---|---|---|---|---|
   | **BPM Cameras** ("Music Catalogue", engine `beatloop` v1.3) | `bpmcams/beatloop.py` (2059 lines), `bpmcams/music_catalog.json`, helpers in `bpmcams/__init__.py` | 35 presets (21 patterns), plus 3 "cameras only" recipes | **yes**: imports only `bisect`, `copy`, `math` | built from a beat list; every change in motion lands on a beat |
   | **Eduard cameras**, cut plan and shake | `bpmcams/eduard.py` (445 lines) | 14 moves | **yes**: imports `math`, `random` | cuts on whole beats; moves are in seconds |
   | **Machine Shots** (Machine Shot Lab kit) | `shots/msk_kit/*`, `shots/library.json`, `shots/retime.py`, `shots/sampler.py`, `shots/sample_job.py` | 369 | no. Each shot is built with bpy F-curves in a background Blender, recorded 8 times a frame, then retimed to the song's bars with numpy | retimed to bars; the "music" shots land on beats |
   | **Drum Cam** (cut placement on drum hits, over Machine Shots) | `shots/drumcam.py` | 4 presets | yes (numpy) | cuts on kick, snare, fill and crash moments |
   | **Orbit rig** and orbit presets | `viz/scene.py:271-383` (drivers), `orbits.py` | 5 rig modes, 6 presets | simple driver expressions plus a numpy speed plan | bars, beats, kick, snare, drop |
   | **Kinetic** simple camera moves | `kinetic/motion.py:176-249` | 10 moves | no (bpy keys and drivers), but the math is trivial | none |

2. **What to port.** Copy `beatloop.py` and `eduard.py` verbatim, plus four helpers from `bpmcams/__init__.py`:
   `beats_for` (lines 208-247), `key_times` (251-278), `view_quat` (281-332) and `bpm_subject` (336-349). That gives
   35 + 14 presets with no dependencies. To verify the port, Mixxer's `tests/test_bpmcams.py` rebuilds 210 golden plans
   (35 presets × 6 grids) from `tests/fixtures/beatloop_golden.json` (527 KB) to within 1e-5. Copy that fixture into
   Chimera3D's tests. Re-implementing from the formulas in Sections 4-6 is possible, but copying is lower risk.
3. **Timing input.** The camera code needs:
   - beat times in seconds;
   - the indices of the beats that start bars (downbeats);
   - beats per bar.

   For a steady song, a bpm plus the time of bar 1's downbeat is enough (`Grid.steady`, or `beats_for(..., steady=(beat0_time, bpm))`).
   The BPM cameras need no onsets. Eduard's shake needs per-frame kick and bass envelopes and where the drops are.
   Drum Cam needs hit times and strengths for kick, snare, hats, toms and cymbals, plus a drums level.
4. **Output of every preset.** `plan.state(f) -> (pos, look, roll_deg, lens_mm)` for a plan frame `f`, which may be
   fractional or outside 1..n. Coordinates are in the subject's frame: x points out of the subject's front, y to its
   left, z up, and the origin is the centre of its footprint on the floor.
   - `look` is the view direction, not normalised. The look-at target is `pos + look`.
   - `plan.cuts`: frames where a new set-up starts.
   - `plan.hits`: `[(frame, kind)]`.
   - `plan.info['camera']`: the fisheye spec, if any.
5. **Blender.** Mixxer keys `location`, `rotation_quaternion` and `data.lens` on a plain camera with no constraints and
   no drivers.
   - **Orientation**: the camera looks down -Z with a level horizon, then is turned by `roll`.
   - **Key times**: one key every half frame, plus one a quarter frame after the last key of a set-up that ends in a cut.
   - **Interpolation**: that last old key is CONSTANT; all other keys are LINEAR.
   - **Motion blur**: on, shutter 0.5, position CENTER.
   - **Camera switching**: timeline markers bound to cameras.

   See Section 13.
6. **User preferences built into the presets.** They came out of the review rounds. Keep them as defaults:
   - Every change in motion lands on a beat: "freeze, then move on the beat" (`bpmcams/beatloop.py:22-27`).
   - A cut lands on the frame nearest its beat.
   - **No zoom or dolly pumps on the beat.** The kit says: "your round-13 notes asked for the cuts to hit the beat with
     no screen pumps (the zooms and pushes on the beat go in the edit later), so every M shot here is camera moves and
     cuts only" (`shots/msk_kit/cuts_spec_r14.py:2-4`). `README.md` (BPM Cameras) says "the lens is the plan's (no zoom pumps)".
   - Heavy motion blur on whips is wanted ("the user's favourite smear", `sectioncams.py` header).
7. **License.** Mixxer is GPL-3.0-or-later (`LICENSE`; `THIRD_PARTY_NOTICES.md` line 3: "Mixxer's own code is
   GPL-3.0-or-later"). Ported or copied camera code makes that Chimera3D module GPL-3.0-or-later, unless the copyright
   holder relicenses it. The user owns both GitHub repos, so they can. Chimera's repo has no LICENSE file. See Section 16.

---

## 1. Source map

| File | Lines | What it holds |
|---|---|---|
| `bpmcams/beatloop.py` | 1-2059 | **The BPM-camera engine v1.3** ("verbatim copy of the lab's"; md5 `9d7e3fe1063eb200b2e466db4e1c9b16`). Pure Python. |
| ↳ | 47-97 | constants: `FPS`, whip constants (`TAU`, `WM`, `WE`, `AW`, `TH0/TH1`), looks (`STD` ... `OVER`, `LOW`, `HIGH`, `MIX`, `FLAT`), tempo rules (`STEPS`, `SNAP_DEG`, `SNAP_W24`, `MIN_GAP`, `BEAT_PACE`, `CUT_GAP`, `FILL_SCALE`, `K_IN`, `K_OUT`) |
| ↳ | 100-136 | `interp`, `sig`, `snap_size`, `snap_width`, `feel`, `bar_events` |
| ↳ | 139-277 | `Grid` (beat grid: `steady`, `tempo_map`, `from_beats`, `time`, `beat`, `bar_at`, `bar_pos`, `median_beat`, `loops`) |
| ↳ | 280-324 | `pick_steps`, `step_events` |
| ↳ | 328-392 | `Subject`, `fit_distance`, `_look` |
| ↳ | 396-445 | `Plan`, `_frames` |
| ↳ | 453-627 | whip set-ups: `setup_az`, `setup_sweep`, `wmid_for`, `whip_taus`, `plan_az0`, `plan_az_cyclic`, `cut_shot` |
| ↳ | 630-787 | cut patterns: `_middle_looks`, `cut_events`, `_fills`, `_scaled_tau`, `beat_cuts`, `_pp_merge`, `ping_pong`, `cut_and_snap`, `bar_cut` |
| ↳ | 791-963 | orbit patterns: `_laps`, `_periodic`, `_Drift`, `snap_orbit`, `whip_orbit` |
| ↳ | 967-1156 | `pchip`, `_track`, `_bar_beat_times`, `_flip_kicks`, `_Hops`, `low_close` |
| ↳ | 1160-1290 | `schedule`, `slower`, `_Cycles`, `_polar`, `_lens_d`, `_outline`, `_hug`, `_ease`, `_path`, `_bumps`, `_whip_az` |
| ↳ | 1296-1438 | beat-locked primitives: `_ease_out`, `_env`, `_Kicks`, `_copies`, `_accent_at`, `_BeatClock`, `_kick_orbit`, `_hit_times`, `_merge_hits`, `_rand` |
| ↳ | 1441-1613 | calm patterns: `float_lens`, `tick_orbit`, `tick_circle`, `slide`, `phrase_move`, `sway` |
| ↳ | 1619-1858 | crazy patterns: `slingshot`, `barrel_orbit`, `spiral_dive`, `yoyo`, `sky_drop`, `pendulum` |
| ↳ | 1865-1931 | fisheye series: `FISHEYE`, `FE_*` looks, `fisheye_orbit`, `top_spin` |
| ↳ | 1935-2059 | `PATTERNS`, per-code look lists, **`RECIPES`** (code -> pattern + overrides), `CAMERAS_ONLY`, `section_frames`, `build`, `needs_cycles`, `natural_loop` |
| `bpmcams/music_catalog.json` | - | the 35 presets: code, name, feel, kind, what, recipe, review lines at 85/128/174 bpm, loop bars, tempos turned down (md5 `96556a1c796583596c815a9fe38ddb62`) |
| `bpmcams/__init__.py` | 1-462 | Mixxer's glue: groups (28-35), tempo bands (159-168), `tempo_text` (175-191), `natural_loop` (194-204), **`beats_for`** (208-247), **`key_times`** (251-278), **`view_quat`** (281-332), **`bpm_subject`** (336-349), `make_grid` (352-357), cached `plan` (360-388), `beat_weight` / `hits` (396-418), Auto pools (423-462) |
| `bpmcams/eduard.py` | 1-445 | Eduard_ov's 14 moves (`MOVES` 28-45), cut timing (50-166), `plan` / `pose` (194-342), shake (346-382), telemetry (386-445) |
| `bpmcams/previews/` | - | a 16-frame strip per preset (224 × 126 per frame, `previews.json`: 6 fps) |
| `sectioncams.py` | 1-4393 | camera blocks on the song's bars, keying into Blender: `MixxerShotBlock` (233-280), `fit_subject` (1606-1670), Fit-to-Look (1719-1841), `grid` (1875), `plan` (1912), `block_beats` (2313), **`bpm_plan`** (2323-2356), Eduard context and shake (2382-2478), **`_bpm_keys`** (2496-2527), **`_fisheye`** (2530-2544), `_camera` (2837), **`_fcurve_keys` / `_key_camera`** (2871-2921), fly-through (2944-3044), `_keys_for` (3047), **`apply`** (3079-3246), markers (3328-3410), **`_motion_blur`** (3427-3447), Auto Shots (4055-4351) |
| `shots/__init__.py` | 1-376 | Machine Shot library access, `AUTO` label pools (63-74), `AUTO_TIER` (78-85), `SYNC_AUTO` (115-130), favourites (151-203), `pace_class` (223-240), `shot_class` (243-252), `tempo_changes` (293-329), `split_parts` (332-352) |
| `shots/library.json` | - | 369 Machine Shots: code, title, desc, cat, frames, machine, kind, tempo |
| `shots/retime.py` | 1-327 | recorded shot rows -> song bars: `Grid` (42-93), `Shot` (105-168), `auto_bars` (172-188), `felt_speed` (191-195), `Section` (203-220), `section_keys` (232-275), **`to_world`** (286-313), `continuous` (316-322) |
| `shots/drumcam.py` | 1-320 | Drum Cam presets, pools and cut placement |
| `shots/sample_job.py`, `shots/sampler.py` | - | record a Machine Shot in a background Blender round a box: 8 samples a frame, 13 values each |
| `shots/msk_kit/` | - | the Machine Shot Lab kit (Blender): `shotlab.py` (rigs, `K` keys, `anim`, shake), `presets.py` (easing presets), `cutcore.py` and `beatcore.py` (pure Python), `cuts_spec*.py` (C-shots and M-shots as data), `shots*.py` (bpy shot builders), `catalog.py` (code -> builder) |
| `orbits.py` | 1-402 | orbit presets (`PRESETS` 32-39), `speed_plan` (67-156), feel speeds (171-189), `phase_curve` (201-223), `MixxerOrbit` defaults (338-351) |
| `viz/scene.py` | 271-383 | `CAM_KNOBS` (271-288) and the orbit camera rig's driver expressions (`camera_rig` 294-339, `pivot_driver` 350-381) |
| `kinetic/motion.py` | 123-249 | `shake`, `camera_move` (10 simple moves), `_handheld` |
| `engine/beats.py`, `engine/tempomap.py`, `engine/channels.py`, `engine/analyze.py`, `engine/feel.py` | - | beat, downbeat and tempo-map detection, hit envelopes, beat/bar channels, intensity and "feel" |
| `transport.py` | 34-300 | the song's clock: `frame_at` (73), `grid_cache` (106-134), beat and bar position helpers |
| `songfeel.py`, `tempo_ui.py`, `tempocheck_ui.py`, `camstrip.py`, `shotlib.py`, `camlines_ui.py`, `shots_ui.py`, `kinsync.py` | - | UI and plumbing. No camera math, except `songfeel` (the feel factor and intensity used to pick a pace) and `kinsync._clock_expr` (beat, kick and bar clocks for drivers) |
| `tests/test_bpmcams.py` | 1-470 | plain-Python tests: golden plans, `beats_for`, `key_times` (clean cuts under motion blur), `view_quat`, Auto pools |
| `tests/fixtures/beatloop_golden.json` | - | 210 golden plans: grids, subjects and 27 sampled states per plan |
| `tests/bl_bpmcams.py`, `bl_shots.py`, `bl_favshots.py`, `bl_kinetic.py`, `bl_eduard.py` | - | background-Blender tests: keyed camera equals the plan within 1 mm and 0.1°, clean cuts, markers, motion blur, fisheye in Cycles |
| `README.md` | 3598-4125 | user-facing description: Orbit presets, Section cameras, Camera lines, Favourites, Auto Shots by pace, **BPM Cameras**, Auto Shots with Eduard's timing |

---

## 2. (a) Preset families and every preset

"High motion" ratings: for the BPM cameras I use Mixxer's own pace pools (`bpmcams/__init__.py:423-430`): fast = **YES**,
medium = medium, calm = no. For Machine Shots see the rule in Appendix A.

### 2.1 BPM Cameras: the Music Catalogue, 35 presets

The library groups (`bpmcams/__init__.py:28-34`):

| Group | Label | Description (verbatim) |
|---|---|---|
| ALL | All | Every BPM camera |
| FAV | Favourites | Your starred BPM cameras |
| BEST | Best | Your favourite music shots, rebuilt from the beats |
| BEAT | Beat | Snaps, whips and cuts on every beat |
| CALM | Calm | Small moves on the beat, holding between |
| CRAZY | Crazy | Slingshots, rolls, dives and blasts on the beat |
| FISHEYE | Fisheye | A full-frame fisheye on the beat (renders in Cycles only) |

The catalogue's own summary (`music_catalog.json` field `how`, verbatim):

> Every shot is built from the beats, and every change in motion lands on one: hits (snaps, whips, cuts) come on every
> beat up to about 200 bpm (every second beat only above that), and the continuous shots move in lunges that leave on
> their beat at full speed and settle before the next, so they freeze, then move on the beat. Cut shots cut on every
> beat up to about 143 bpm (M240-3 up to 200) and keep cutting on every beat as a song speeds up; a song that starts
> quicker gets a cut every second beat with a snap on the beat between. Snaps grow with the time between them, orbits
> make whole laps per loop, and every cut lands on the frame nearest its beat. Energy 0..1.5 (1 by default) makes a shot
> calmer or busier. Every shot loops. The fisheye shots (MF) need Cycles. No beat lights: those belong to a separate tool.

"Turned down at" lists the tempo bands where the user rejected a preset in review. Auto never picks it there; by hand it
still works. The bands (`bpmcams/__init__.py:159-162`): `'085'` below 105 bpm, `'128'` below 150, `'174'` from 150.

| Code | Name | Group | Kind | Auto pace pool(s) | High motion | Turned down at | Loop bars @85/128/174 | What it does (verbatim, music_catalog.json "what") |
|---|---|---|---|---|---|---|---|---|
| M240-3 | Half-Bar Cuts | best | cuts | fast | YES | - | 4/4/4 | A whip cut every half second through sixteen views: floor, high, close, long lens, top and Dutch. High energy. |
| M240-4 | Whip Orbit | best | orbit | medium | medium | - | 8/8/8 | No cuts: laps that whip past every half second and slow between. Loops. |
| M60-3 | Beat Cuts, Slow | best | cuts | calm | no (calm) | - | 4/4/4 | A whip cut every second (every beat at 60) through eight views. |
| M60-2 | Long Cuts | best | cuts | calm | no (calm) | - | 4/4/4 | A whip cut every two seconds: standard, floor, high Dutch, standard. Calm. |
| M240-9 | Ping-Pong Cuts | best | ping-pong | fast | YES | 174 | 4/4/4 | A whip cut every half second, every view whipping the other way round from the last. |
| C15-10 | Low and Close Loop | best | loop | medium | medium | - | 4/4/4 | Low and close round the loader, a snap on every beat, the loop whip on the downbeat and the tilt rocking once a bar (on quick songs a hop up and back down on every beat 4). Seamless. |
| MB2 | Snap Orbit, Low and High | beat | orbit | medium | medium | - | 4/4/4 | Snaps round the lift on every step, and every downbeat's snap also cranes the camera from down low to up high, or back down. |
| MB3 | Whip Orbit, Weave | beat | orbit | medium | medium | - | 4/4/4 | One orbit, no cuts, whipping past on every step and slowing between, weaving in close and high, then back out and low, every two bars. |
| MB6 | Low and Close Loop, Excavator | beat | loop | medium | medium | 174 | 4/4/4 | C15-10 on the excavator: low and close, a snap on every step, the loop whip on the downbeat and the tilt rocking once a bar. |
| MB7 | 1, 2, 3, Cut | beat | cuts | fast | YES | 128,174 | 4/4/4 | Every bar: on beats 1, 2 and 3 the camera kicks round the excavator and up a little, each kick bigger than the last, holds, then a big jump cut on beat 4 to a new view that whips off on the beat. |
| MB8 | Ping-Pong See-Saw | beat | ping-pong | medium+fast | YES | - | 4/4/4 | Ping-pong cuts round the lift on every beat: high every time it whips forward, low every time it whips back, the see-saw carrying on through the loop. |
| MB8h | Ping-Pong See-Saw, Half Time | beat | ping-pong | none | YES (MB8 in half time) | - | 4/4/4 | MB8 in half time on fast songs: over about 143 bpm a cut every second beat with nothing between; slower songs cut on every beat, as MB8 does. |
| MB9 | Handheld Float | calm | still | calm | no (calm) | - | 4/4/4 | A long lens from the front three-quarter riding the beat like a camera on someone's shoulder: on every beat it bobs to a new spot, a little pan, tilt and roll, and holds there; every downbeat it nods down and pushes in a touch. |
| MB10 | Tick Orbit | calm | still | calm | no (calm) | - | 4/8/8 | Holds still and ticks a few degrees round the lift on every beat, like a clock, one way for a phrase and back the other way for the next. |
| MB21 | Tick Orbit, Full Circle | calm | still | calm | no (calm) | - | 8/8/8 | MB10's ticks all the way round the lift: still between beats, a tick round on every beat like a clock's second hand, a full circle every eight bars. |
| MB15 | Slingshot | crazy | orbit | fast | YES | - | 4/4/4 | Once a bar: winds back on the last beat, lets go on the downbeat, whipping three-quarters of the way round the excavator at full speed, banking and dipping low, and brakes to a stop on the third beat. |
| MB16b | Barrel Roll, Every Beat | crazy | orbit | fast | YES | - | 4/4/4 | A fast orbit round the lift that lunges round on every beat, and every beat also pushes the camera an eighth of the way round a barrel roll: a full roll every two bars, never level. |
| MB17 | Spiral Dive | crazy | orbit | fast | YES | - | 4/4/4 | Spirals down from high over the loader to skim the floor and back up every loop in lunges on the beat: freeze, then move on the beat, the downbeat's lunge the biggest, rolling into the spin as it gets low. |
| MB18 | Yo-Yo Blast | crazy | orbit | fast | YES | 085 | 4/4/4 | Orbits the excavator with a lunge on every beat, blasting out and up on the downbeat, holding out wide, and swinging back in on the last beat to be close again right on the next downbeat. |
| MB19 | Sky Drop | crazy | orbit | fast | YES | - | 1/2/2 | A whole lap round the lift every bar or two in moves on the beat: skims past low and close at full speed off the downbeat, climbs high and wide on the beats after and drops back down into the next downbeat. |
| MB20 | Pendulum, Wild | crazy | swing | fast | YES | - | 1/1/1 | Holds high at one side of the loader, and on every beat throws itself across the front, low and banked through the middle, easing up into the other side and holding there for the next beat. |
| MF1 | Fisheye Skate Orbit | fisheye | orbit | medium | medium | - | 4/4/4 | Low and close round the loader with a fisheye, keeping the same small gap all the way round, lunging on every beat and leaning into each lunge like a skater. |
| MF2 | Fisheye Cuts | fisheye | cuts | fast | YES | - | 4/4/4 | Whip cuts on the beat between close fisheye views of the excavator: low, straight down from the top, up from the floor, high, the front corner, Dutch and side. |
| MF3 | Fisheye See-Saw | fisheye | ping-pong | fast | YES | - | 4/4/4 | Ping-pong cuts close round the lift with a fisheye: high and over every time it whips forward, down at the floor every time it whips back. |
| MF4 | Top-Down Spin | fisheye | spin | medium | medium | - | 4/4/4 | Straight down over the excavator with a fisheye, the picture turning a step on every beat, a full turn every four bars, dropping closer on each downbeat and lifting back on beat 3. |
| MF5 | Floor Sweep | fisheye | swing | medium | medium | - | 1/1/1 | Just off the floor in front of the loader, looking up with a fisheye, swinging from one side to the other on every beat and holding there. |
| MF6 | Fisheye Drop | fisheye | orbit | fast | YES | - | 2/4/4 | A lap round the lift every two bars with a fisheye, the big moves on the 4s: low and close through one bar, a big jump up on its beat 4, high and wide through the next, and a big drop back down on its beat 4. |
| MF7b | Fisheye Barrel Roll, Every Beat | fisheye | orbit | fast | YES | - | 4/4/4 | MB16b with a fisheye: close round the lift, a lunge and an eighth of a barrel roll on every beat, a full roll every two bars. |
| MF8 | Fisheye Ollie | fisheye | orbit | fast | YES | - | 4/4/4 | MF1 with a jump on the 4s: low and close round the loader on beats 1, 2 and 3, and on beat 4 it jumps up over the loader and lands back down on the downbeat. |
| MF9 | Fisheye Low and Close | fisheye | loop | medium | medium | - | 4/4/4 | C15-10 with a fisheye on the excavator: low and close, a snap on every beat, the loop whip on the downbeat, and the up-down on the 4s: up on beat 4 of one bar, down on beat 4 of the next. |
| MF10 | Fisheye Spiral Dive | fisheye | orbit | fast | YES | - | 4/4/4 | Spirals down from high over the lift to skim the floor and back up every four bars with a fisheye, lunging on every beat, the biggest lunge on beat 4. |
| MF11 | Fisheye Slingshot | fisheye | orbit | fast | YES | - | 4/4/4 | MB15 with a fisheye: winds back on beat 4, lets go on the downbeat, whipping three-quarters of the way round the excavator close up, banking and dipping low. |
| MF12 | Fisheye Yo-Yo | fisheye | orbit | fast | YES | - | 4/4/4 | Lunges round the loader on every beat with a fisheye, blasting out and up on the downbeat and swinging back in on beat 4 to be right up close on the next downbeat. |
| MF13 | Fisheye Tick Circle | fisheye | still | calm | no (calm) | - | 4/4/4 | Holds still and ticks round the lift on every beat like a clock, with a fisheye, a bigger tick on beat 4, a full circle every four bars. |
| MF14 | Fisheye Crane Snaps | fisheye | orbit | fast | YES | - | 4/4/4 | Snaps round the loader on every beat with a fisheye; beat 4 gets a bigger snap that also cranes the camera from the floor to high over the loader, or back down. |

What each preset does in each tempo band (the review lines, `music_catalog.json` field `at`, verbatim; the times are for
85, 128 and 174 bpm):

| Code | 85 bpm | 128 bpm | 174 bpm |
|---|---|---|---|
| M240-3 | a cut every beat (0.71 s) | a cut every beat (0.47 s) | a cut every beat (0.34 s) |
| M240-4 | a hit every beat (0.71 s) | a hit every beat (0.47 s) | a hit every beat (0.34 s) |
| M60-3 | a cut every 2 beats (1.41 s) | a cut every 2 beats (0.94 s) | a cut every bar (1.38 s) |
| M60-2 | a cut every bar (2.82 s) | a cut every bar (1.88 s) | a cut every bar (1.38 s) |
| M240-9 | a cut every beat (0.71 s) | a cut every beat (0.47 s) | a cut every 2 beats (0.69 s), nothing between |
| C15-10 | a snap every beat (0.71 s), the tilt rocking once a bar | a snap every beat (0.47 s), the tilt rocking once a bar | a snap every beat (0.34 s), a hop on every beat 4 |
| MB2 | a hit every beat (0.71 s) | a hit every beat (0.47 s) | a hit every beat (0.34 s) |
| MB3 | a hit every beat (0.71 s) | a hit every beat (0.47 s) | a hit every beat (0.34 s) |
| MB6 | a snap every beat (0.71 s), the tilt rocking once a bar | a snap every beat (0.47 s), the tilt rocking once a bar | a snap every beat (0.34 s), a hop on every beat 4 |
| MB7 | a kick on beats 1, 2 and 3, a cut on beat 4, every bar | a kick on beats 1, 2 and 3, a cut on beat 4, every bar | a kick on beats 1, 2 and 3, a cut on beat 4, every bar |
| MB8 | a cut every beat (0.71 s) | a cut every beat (0.47 s) | a cut every beat (0.34 s) |
| MB8h | a cut every beat (0.71 s) | a cut every beat (0.47 s) | a cut every 2 beats (0.69 s), nothing between |
| MB9 | bobs every beat (0.71 s), nods every bar | bobs every beat (0.47 s), nods every bar | bobs every beat (0.34 s), nods every bar |
| MB10 | ticks every beat (0.71 s), turning back every 2 bars (5.6 s) | ticks every beat (0.47 s), turning back every 4 bars (7.5 s) | ticks every beat (0.34 s), turning back every 4 bars (5.5 s) |
| MB21 | ticks every beat (0.71 s), a full circle every 8 bars | ticks every beat (0.47 s), a full circle every 8 bars | ticks every beat (0.34 s), a full circle every 8 bars |
| MB15 | a slingshot every bar | a slingshot every bar | a slingshot every bar |
| MB16b | lunges every beat (0.71 s), a roll in 8 hits on the beat, always rolling | lunges every beat (0.47 s), a roll in 8 hits on the beat, always rolling | lunges every beat (0.34 s), a roll in 8 hits on the beat, always rolling |
| MB17 | lunges every beat (0.71 s), down and up every 4 bars | lunges every beat (0.47 s), down and up every 4 bars | lunges every beat (0.34 s), down and up every 4 bars |
| MB18 | lunges every beat (0.71 s), out and back every bar | lunges every beat (0.47 s), out and back every bar | lunges every beat (0.34 s), out and back every bar |
| MB19 | moves every beat (0.71 s), a dive every bar (2.8 s) | moves every beat (0.47 s), a dive every 2 bars (3.8 s) | moves every beat (0.34 s), a dive every 2 bars (2.8 s) |
| MB20 | side to side every beat (0.71 s) | side to side every beat (0.47 s) | side to side every beat (0.34 s) |
| MF1 | lunges every beat (0.71 s) | lunges every beat (0.47 s) | lunges every beat (0.34 s) |
| MF2 | a cut every beat (0.71 s) | a cut every beat (0.47 s) | a cut every beat (0.34 s) |
| MF3 | a cut every beat (0.71 s) | a cut every beat (0.47 s) | a cut every beat (0.34 s) |
| MF4 | turns a step every beat (0.71 s), a full turn every 4 bars | turns a step every beat (0.47 s), a full turn every 4 bars | turns a step every beat (0.34 s), a full turn every 4 bars |
| MF5 | side to side every beat (0.71 s) | side to side every beat (0.47 s) | side to side every beat (0.34 s) |
| MF6 | moves every beat (0.71 s), a jump up or down on every beat 4 | moves every beat (0.47 s), a jump up or down on every beat 4 | moves every beat (0.34 s), a jump up or down on every beat 4 |
| MF7b | lunges every beat (0.71 s), a roll in 8 hits on the beat, always rolling | lunges every beat (0.47 s), a roll in 8 hits on the beat, always rolling | lunges every beat (0.34 s), a roll in 8 hits on the beat, always rolling |
| MF8 | lunges every beat (0.71 s), a jump on every beat 4 | lunges every beat (0.47 s), a jump on every beat 4 | lunges every beat (0.34 s), a jump on every beat 4 |
| MF9 | a snap every beat (0.71 s), up or down on every beat 4 | a snap every beat (0.47 s), up or down on every beat 4 | a snap every beat (0.34 s), up or down on every beat 4 |
| MF10 | lunges every beat (0.71 s), the biggest on beat 4, down and up every 4 bars | lunges every beat (0.47 s), the biggest on beat 4, down and up every 4 bars | lunges every beat (0.34 s), the biggest on beat 4, down and up every 4 bars |
| MF11 | a slingshot every bar | a slingshot every bar | a slingshot every bar |
| MF12 | lunges every beat (0.71 s), out and back every bar | lunges every beat (0.47 s), out and back every bar | lunges every beat (0.34 s), out and back every bar |
| MF13 | ticks every beat (0.71 s), a bigger tick on beat 4, a full circle every 4 bars | ticks every beat (0.47 s), a bigger tick on beat 4, a full circle every 4 bars | ticks every beat (0.34 s), a bigger tick on beat 4, a full circle every 4 bars |
| MF14 | snaps every beat (0.71 s), a crane up or down on every beat 4 | snaps every beat (0.47 s), a crane up or down on every beat 4 | snaps every beat (0.34 s), a crane up or down on every beat 4 |

Recipes as listed in the catalogue. In code, the look lists are given as Python objects (Section 4.6); the catalogue
omits them.

| Code | recipe (music_catalog.json "recipe", which mirrors beatloop.RECIPES) |
|---|---|
| M240-3 | `{"pattern": "beat_cuts", "whips": "scaled", "cut_gap": 0.3, "pace": 0.5}` |
| M240-4 | `{"pattern": "whip_orbit", "loop_bars": 8, "pace": 0.5}` |
| M60-3 | `{"pattern": "beat_cuts", "pace": 1.0}` |
| M60-2 | `{"pattern": "beat_cuts", "pace": 2.0, "wmid": 24.0}` |
| M240-9 | `{"pattern": "ping_pong", "whips": "scaled", "fill": false, "pace": 0.5}` |
| C15-10 | `{"pattern": "low_close", "fast_rock": "hop", "pace": 0.5}` |
| MB2 | `{"pattern": "snap_orbit", "height": ["steps", 0.35, 3.0], "lens": 20.0, "d": 0.95, "pace": 0.5}` |
| MB3 | `{"pattern": "whip_orbit", "weave": [0.72, 2.0, 1.0, 0.5], "pace": 0.5}` |
| MB6 | `{"pattern": "low_close", "h": 0.5, "d": 0.62, "lens": 20.0, "tilt": 1.1, "bob": 0.22, "fast_rock": "hop", "pace": 0.5}` |
| MB7 | `{"pattern": "bar_cut", "out_whip": false, "wmid": 6.0, "settle": 0.7, "p": 2.5, "pace": 0.5}` |
| MB8 | `{"pattern": "ping_pong", "cyclic": true, "cut_gap": 0.3, "pace": 0.5}` |
| MB8h | `{"pattern": "ping_pong", "cyclic": true, "cut_gap": 0.42, "fill": false, "pace": 0.5}` |
| MB9 | `{"pattern": "float_lens", "pace": 0.5}` |
| MB10 | `{"pattern": "tick_orbit", "pace": 0.5}` |
| MB21 | `{"pattern": "tick_circle", "pace": 0.5}` |
| MB15 | `{"pattern": "slingshot", "pace": 0.5}` |
| MB16b | `{"pattern": "barrel_orbit", "roll_steps": 8, "roll_every": 2, "pace": 0.5}` |
| MB17 | `{"pattern": "spiral_dive", "pace": 0.5}` |
| MB18 | `{"pattern": "yoyo", "pace": 0.5}` |
| MB19 | `{"pattern": "sky_drop", "pace": 0.5}` |
| MB20 | `{"pattern": "pendulum", "pace": 0.5}` |
| MF1 | `{"pattern": "fisheye_orbit", "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF2 | `{"pattern": "beat_cuts", "cut_gap": 0.3, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF3 | `{"pattern": "ping_pong", "cyclic": true, "cut_gap": 0.3, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF4 | `{"pattern": "top_spin", "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF5 | `{"pattern": "pendulum", "az": 0.0, "amp": 60.0, "low": 0.2, "high": 0.6, "near": 0.22, "far": 0.3, "bank": 10.0, "hug": true, "aim": 1.2, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF6 | `{"pattern": "sky_drop", "low": 0.3, "high_d": 0.42, "near": 0.18, "far": 0.32, "bank": 18.0, "hug": true, "lens": 24.0, "jumps": "4s", "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF7b | `{"pattern": "barrel_orbit", "roll_steps": 8, "roll_every": 2, "hug": 0.26, "h": 0.9, "speed": 110.0, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF8 | `{"pattern": "fisheye_orbit", "ollie": 1.1, "ollie_gap": 0.35, "accent": 1.8, "accent_pos": 3, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF9 | `{"pattern": "low_close", "rock": "4s", "hug": 0.12, "h": 0.25, "tilt": 1.0, "bob": 0.1, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF10 | `{"pattern": "spiral_dive", "hug": 0.14, "low": 0.3, "over": 0.3, "tilt": 25.0, "accent": 1.6, "accent_pos": 3, "bank": 20.0, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF11 | `{"pattern": "slingshot", "hug": [0.25, 0.14], "h": 1.0, "dip": 0.6, "bank": 24.0, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF12 | `{"pattern": "yoyo", "hug": [0.08, 0.28], "h_near": 0.5, "h_far_d": 0.38, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF13 | `{"pattern": "tick_circle", "hug": 0.22, "h": 0.9, "accent": 2.0, "accent_pos": 3, "loop_bars": 4, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |
| MF14 | `{"pattern": "snap_orbit", "hug": [0.24, 0.12], "height": ["steps4", 0.3, 1.9], "accent": 1.6, "lens": 24.0, "camera": {"type": "FISHEYE", "lens": 14.6, "fov": 180.0}, "pace": 0.5}` |

`CAMERAS_ONLY` (`beatloop.py:2013-2017`): the cameras of three favourites that originally carried beat lights. They are
not in the catalogue or the UI, but they build:
`'M240-37': ping_pong(looks=FLAT, roll=16.0)` (240, Halo, Pendulum), `'M120-19': snap_orbit(h=1.2)` (120, Halo Chase),
`'M120-18': beat_cuts(looks=M120_14_LOOKS)` (120, Tubes From Above).

Four patterns are defined but no preset uses them: `cut_and_snap` (whip cut every second step, snap between), `slide`
(long-lens slide along the side), `phrase_move` (ease between two looks each phrase) and `sway` (gentle calm pendulum).
They are described in Section 5 for completeness.

Presets dropped in review and not shipped: MB11-MB14, MB16 and MF7 (`tests/test_bpmcams.py:134`).

### 2.2 Eduard cameras: 14 moves (`bpmcams/eduard.py:28-45`)

They are ported from the user's "/eduard" skill kit (Eduard Lab, kit `2026-10-20.7`). The numbers were measured on
Eduard_ov's dubstep and riddim visualizer reels. They are picked by Auto Shots in "Eduard" mode, or Shift-clicked onto a
camera. They have no previews and are not in the Shots view.

| Code | Kit move | Name | What (verbatim) | High motion |
|---|---|---|---|---|
| ED1 | worm_push | Worm Push | Low and close on 15 mm, looking up, pushing in (in a build: faster and faster toward the drop) | medium (build: YES) |
| ED2 | drop_punch | Drop Punch | The drop's lunge: rushes in on the downbeat at 4 x a second, gone within a second, then a slow push | **YES** |
| ED3 | rush_in | Rush In | A fast straight dolly at the subject from up to 4 x its size out | **YES** |
| ED4 | pull_out | Pull Out | Dollies back out of a close-up | medium |
| ED5 | orbit_sway | Orbit Sway | A slow orbit, its tilt swaying over two bars | no |
| ED6 | orbit_whip | Orbit Whip | Whips round at 150 degrees a second off the cut and settles into a drift | **YES** |
| ED7 | ground_skim | Ground Skim | Just off the floor, a pass across the front on 14 mm | **YES** |
| ED8 | underbelly | Underbelly | On the floor at the subject's edge, looking up its side, spinning | **YES** |
| ED9 | fly_past | Fly Past | A straight pass at mid height | **YES** |
| ED10 | spiral_in | Spiral In | Orbits in while its push speeds up | **YES** |
| ED11 | rise_reveal | Rise Reveal | Cranes up from the floor to two thirds of the subject's height | medium |
| ED12 | detail_drift | Detail Drift | Close on one side on 28 mm, drifting | no |
| ED13 | dutch_hold | Dutch Hold | Held at an 18 degree tilt, breathing in and out | no |
| ED14 | pull_away | Pull Away | Pulls back and rises (an outro) | no |

The README's longer description of each move (`README.md` "Auto Shots with Eduard's timing") matches the formulas in
Section 6.

### 2.3 Machine Shots: 369 presets in 10 categories

`shots/library.json`: `{version: 1, count: 369, categories, preview: {frames 16, width 224, height 126}, shots}`. The
categories, verbatim:

| Key | Label | Description | Count |
|---|---|---|---|
| ORBIT | Orbit | Circles and arcs round the machine | 19 |
| PUSH | Push | Push in, pull out and punch in | 16 |
| SLIDE | Slide | Tripod, slider, crane and fly-by moves | 15 |
| WHIP | Whip | Fast whips, snaps and slingshots | 33 |
| DRONE | Drone | FPV dives, laps and drone spins | 49 |
| LENS | Lens | Focus pulls, dolly zooms and lens tricks | 15 |
| LIGHTS | Lights | Light reveals and moving lights | 59 |
| CUTS | Cuts | Cut sequences: every cut hides in a whip | 72 |
| FLAT | Flat | Orthographic: no perspective | 31 |
| MUSIC | Music | Cut on the beat at 60, 120 or 240 bpm | 60 |

The full list, with every title and description and a motion rating, is in **Appendix A**. Code prefixes
(`shots/msk_kit/catalog.py:1-14`): O orbit, P push/pull/zoom, T tripod and track, H handheld and cuts, A abstract, W whip
timing (O2b-4's Inverse S on other moves), C cut shots, X orthographic, M music cuts. A letter suffix (P7a/P7b) is a
version of the same shot; `-n` is one of several kept iterations.

All 369 were built round three review machines: KX033 excavator (K), SCL1000 track loader (S), and JLG 450AJ/E400AJPN
boom lift (J). Their boxes (`shots/msk_kit/shotlab.py:97`) are KX033 4.416 × 1.674 × 2.82 m, SCL1000 2.756 × 0.936 × 1.42,
JLG450AJ 6.584 × 2.358 × 2.298 and E400AJPN 6.726 × 1.5 × 1.92. Mixxer rebuilds a shot round a box with the subject's
proportions at the size of the machine it was made on, records it, then scales it to the subject (Section 7.5). No
machine .blend files are needed: `shotlab.Box` stands in for the machine (`shotlab.py:319-346`).

Default favourites (`shots/__init__.py:151`): M240-37, M120-19, M120-18, M240-3, M240-4, M60-3, M60-2.

Section-label pools for suggestions (`shots/__init__.py:63-74`, `AUTO`):

| Label | Shots |
|---|---|
| Intro | O7, A36-1, O1, A8, T1, O3 |
| Verse | A36-1, O1, A36-2, O6, A8, A39-1 |
| Build | O4, T4, A26-1, A40, O6, A27-2 |
| Drop | M120-16, A38-3, M240-9, A50, C15-10, A39-4, M120-11, A24-6 |
| Main | A38-3, A39-4, C15-10, A50, M120-5 |
| Groove | A36-2, A39-1, A46, O1 |
| Break | T1, P7a, O9, A21, X1 |
| Bridge | O9, A21, X4, T2 |
| Chorus | A38-3, A39-4, M120-16, A50 |
| Outro | P3, A35, O8, T4 |

How frantic each of those is (`AUTO_TIER`, `shots/__init__.py:78-85`):
- low: O7 O1 A8 T1 O6 T4 P7a O9 A21 X1 X4 T2 P3
- mid: A36-1 O3 A36-2 O4 A39-4 O8
- high: A39-1 A26-1 A40 A27-2 M120-16 A38-3 M240-9 A50 C15-10 M120-11 A24-6 M120-5 A46 A35

On-the-beat pools by pace (`SYNC_AUTO`, `shots/__init__.py:115-130`; `'*'` is the pace's general list, the labelled
lists go first):
- calm (0): `*` M60-6 M60-2 M60-8 M60-9 M60-3 M60-7 M60-5; Intro M60-6 M60-5 M60-2; Outro M60-5 M60-6 M60-2; Break M60-6 M60-2 M60-8; Bridge M60-6 M60-9 M60-5; Build M60-10 M60-9 M60-8; Verse M60-6 M60-8 M60-2.
- medium (1): `*` M120-11 C15-10 M120-6 M120-3 M120-10 C15-11 M120-5 M120-7 M120-8; Build M120-9 M120-10 M120-3; Drop M120-8 C15-11 M120-6 C15-10; Main C15-10 M120-6 M120-10 M120-8; Chorus M120-6 C15-10 M120-8; Verse M120-3 M120-11 C15-10; Groove M120-11 C15-10 M120-3; Intro M120-11 M120-5 M120-7; Break and Bridge M120-5 M120-11 M120-7; Outro M120-5 M120-7 M120-11.
- fast (2): `*` M240-3 M240-4 M240-7 M240-9 M240-5 M240-6 M240-10 M240-12; Build M240-8 M240-14 M240-5; Drop M240-3 M240-9 M240-4 M240-7; Main M240-3 M240-4 M240-7 M240-9; Chorus M240-7 M240-3 M240-4; Groove M240-4 M240-9 M240-3; Intro M240-5 M240-4; Outro M240-6 M240-5.

### 2.4 Drum Cam: 4 presets (`shots/drumcam.py:23-27`)

| Key | Name | Where it cuts (verbatim) |
|---|---|---|
| KICK | Kick Cuts | A new shot where a kick lands on the 1 |
| SNARE | Snare Snaps | A new shot on a snare hit (the backbeat), on its beat |
| FILLS | Fills & Crashes | A new shot after a drum fill, on a crash, or where the drums come back in |
| BUSY | Busier = Faster | Kick cuts that come quicker the busier the drums get (Change Every is the slowest they go) |

"Change Every" (`EVERY`, lines 31-35) can be 1, 2, 4, 8 or 16 bars; SECTION (100: one shot per section); or SONG (200: no
cuts). It can be keyframed along the song. Shot pools by how hard the drums play (lines 41-54):

| Preset | low | mid | high |
|---|---|---|---|
| KICK | O1 O7 A36-1 O6 A8 T1 | A33 A26-2 A30-3 A9 W14 O2b-1 A37-1 | W1 W4 A3 A24-6 O2b-2 W13 W16 C8 |
| SNARE | O2 A8 T2 O3 | A39-1 A39-5 A3 W9 O2b-4 | P5 C17-3 A28-4 W11 A39-1 C8 |
| FILLS | O4 T4 O8 T8 P3 | A25-1 A26-1 A40 A35 W5 W6 A34 | A24-6 A27-2 A37-2 A9b A33 A37-5 |
| BUSY | O1 A36-1 A36-2 O6 T1 O7 | A33 A26-2 A30-3 A9 W14 A25-2 | W1 W4 A3 A24-6 C8 A39-1 |

Rules are in Section 8.

### 2.5 Orbit presets and the orbit rig's modes

Orbit presets (`orbits.py:32-39`, verbatim descriptions):

| Key | Name | Description | High motion |
|---|---|---|---|
| LOOK | The Look's own | The orbit the Look set up (a swing, or the Look's own turn) | no |
| L4 | 360° in 4 bars | A full turn every 4 bars, steady, on the beat | medium |
| L8 | 360° in 8 bars | A full turn every 8 bars, steady, on the beat | no |
| L16 | 360° in 16 bars | A full turn every 16 bars, steady, on the beat | no |
| L32 | 360° in 32 bars | A full turn every 32 bars, steady, on the beat | no |
| AUTO | 360° following the song | Calm in the intro and breaks, faster in the verses, speeding up through builds, fastest in the drop: smooth speed changes, every section starting on a quarter turn, head-on when a drop hits | medium |

Rig modes (`viz/scene.py:273-274`, knob `mode`): 0 orbit (beat-synced), 1 static front, 2 slow drift, 3 tunnel (inside,
looking down +Y), 4 orbit following the song (baked `orbit_phase`). Formulas are in Section 9.

### 2.6 Kinetic simple camera moves (`kinetic/motion.py:176-240`)

orbit, turntable, push_in, pull_out, crane_up, crane_down, truck, fly_by, dolly_zoom, reveal_low (Section 10). These are
non-musical. They are the "basic camera animation" set and none is high motion.

### 2.7 Easing ("timing") presets of the Machine Shot kit (`shots/msk_kit/presets.py:7-20`)

Linear; Hard S 1-3; Expo S; Inverse S 1-3; Landing 1-3; Glide 1-3; Launch 1-3; Overshoot 1-3; Bounce 1-3; Hitch; Hold;
Step; Ratio (log-space distance or focal length); Shake 1-3. Definitions are in Section 7.3.

---

## 3. (d) Timing input: beats, bars, sections, onsets

### 3.1 What each camera system consumes

| System | Needs | Optional |
|---|---|---|
| BPM cameras | beat times (s) and downbeat indices (bar lines), or bpm + bar-1 time; fps; frame count | Energy 0..1.5 |
| Eduard moves | fps, frame count, section kind (`intro`, `verse`, `build`, `drop`, `brk`, `outro`), position in the section (0..1), section length (s), bar length (s), seed | Energy; for the shake: per-frame kick and bass envelopes (0..1), and the drop sections |
| Eduard cut plan | per section: kind, start/end in song beats, `punch` flag | seed |
| Drum Cam | hit times and strengths per channel (kick, snare, hats, toms, cymbals); drums level over time; bar grid | - |
| Orbit rig | per-frame `beat` (continuous beat count), `bar`, `kick` envelope, `snare` envelope, `drop` (0..1), `kick_acc` | - |
| Auto Shots | section list (label, start, end), mean `intensity` (0..1) per stretch, `feel` factor (0.5, 1 or 2), tempo map | favourites |

**The BPM cameras need no onsets and no audio.** A beat list (or a bpm) is enough. Every snap, whip, cut and lunge is
placed on beats of the grid.

### 3.2 Mixxer's beat grid and how a camera gets its beats

Song level: `transport.grid_cache(scene)` (`transport.py:106-134`) returns:
- `bt`: beat times in seconds;
- `b0`: the index of bar 1's downbeat in `bt`;
- `downs`: indices into `bt` of every bar line, taken from the tempo map (5/4 and 7/8 included), or every
  `beats_per_bar` beats through `b0`;
- `pos`: each beat's bar position;
- `tmap`: the tempo map segments;
- `mode`: STEADY, TRACKED or MAP.

The data comes from the scene copy `scene['mixxer_beats']` (`t`, `b0`, `q`, `d`), or from the song's `analysis.json`
under `beats`: `beat_times`, `beat0_index`, `beats_per_bar`, `downbeats`, `tempo_map`, `mode`, `bpm`, `beat0_time`.

Camera level: a camera block spans bars `b0..b1`. `sectioncams.block_beats` (2313-2320) converts them to seconds
`t0, t1` and calls:

```python
def beats_for(bt, downs, bpb, t0, t1, steady=(0.0, 120.0)):      # bpmcams/__init__.py:208
    """... (beat times from its first beat at or after t0 to the beat that closes its last one: t1 when that is a
    beat, else the beat after it; the bar lines among them as plain ints counted from its first beat) ...
    beats before the first or after the last go on at the nearest beat's length, with a bar line every bar's beats.
    Without beats (fewer than two): a steady grid, steady = (bar 1's downbeat time, bpm)."""
```

Algorithm (tolerance `tol = 1e-4`):
1. **Steady grid** (fewer than 2 beats in `bt`): `spb = 60/bpm`; `k0 = ceil((t0 - beat0)/spb - tol/spb)`;
   `k1 = max(k0 + 1, ceil((t1 - beat0)/spb - tol/spb))`; times `beat0 + k*spb` for `k = k0..k1`; bar lines at
   `[k - k0 for k in k0..k1-1 if k % bpb == 0]`.
2. Otherwise, extend `bt` backwards with the first beat's length `d0 = bt[1]-bt[0]` until it reaches `t0`, and forwards
   with the last beat's length `dn` past `t1`. Bar lines are the given `downs` (shifted by the number of prepended
   beats), repeated every `bpb` beats before the first one and every `(downs[-1] - downs[-2])` beats after the last one.
3. `i0 = bisect_left(ext, t0 - tol)`, `i1 = max(i0 + 1, bisect_left(ext, t1 - tol))`. Return `ext[i0:i1+1]` and the bar
   lines in `[i0, i1)` re-indexed from `i0`.

Example (computed): `beats_for([], [], 4, 2.0, 4.0, steady=(0.5, 120.0))` returns
`([2.0, 2.5, 3.0, 3.5, 4.0], [1])`. Here 2.0 s is beat 4 of bar 1, and bar 2 starts at 2.5 s.

The engine grid is `Grid.from_beats(times, downbeats=[int(d) ...], beats_per_bar=bpb)` (`make_grid`, `__init__.py:352`).
Downbeats must be plain Python ints; anything else is read as a time.

`Grid` (`beatloop.py:139-277`): `t[0]` is the downbeat that starts the first bar. `t[-1]` closes the last beat, so four
4/4 bars have 17 times. `bar_list` holds `(first beat index, beats in bar)`.
- `time(b)` maps a fractional beat to seconds: linear between beats, and past the ends at the end beat's length.
- `beat(x)` is the inverse.
- `bar_at(b)` returns `(bar index, beats into that bar)`.
- `bar_pos(b)` returns the fractional bar number.
- `median_beat()`, `bar_dur(i)`, `bar_beat(i) = bar_dur/nb`.

Constructors:
- `Grid.steady(bpm, bars=4, beats_per_bar=4, fps=None)`. With `fps`, the tempo is nudged (well under 1 %) so the grid is
  a whole number of frames long and loops exactly:
  `spb = max(1, round(nb*spb*fps))/fps/nb`.
- `Grid.tempo_map([(bars, bpm_start, bpm_end)], beats_per_bar, fps)`. A glide is computed per beat:
  `t += 60/(b0 + (b1-b0)*(k+0.5)/nb)`.
- `Grid.from_beats(times, downbeats, beats_per_bar)`.

### 3.3 Frames

`section_frames(t_start, t_end, fps, first_frame=1, t_song=0.0)` (`beatloop.py:2020-2027`) returns:
- `fs = first_frame + round((t_start - t_song)*fps)`;
- `origin = t_song + (fs - first_frame)/fps`, the time of plan frame 1, which is the scene frame nearest the first
  downbeat;
- `frames = max(1, fe - fs)`, where `fe = first_frame + round((t_end - t_song)*fps)`.

Pass `origin` and `frames` to `build(...)`. Then every cut lands on the scene frame nearest its beat. Inside the engine,
`fr(t) = 1 + (t - grid.clock0)*fps`, with `clock0 = origin` (default `t[0]`). The default
`n = round((t[-1] - clock0)*fps)`.

Mixxer (`sectioncams.bpm_plan` 2323-2356) plans from the camera's first bar line `P0` to its last `P1`, even past the
song's ends. It keys only the part that shows. Plan frame 1 is scene frame `P0`.

### 3.4 How Mixxer detects beats (for reference; the camera code does not need it)

`engine/beats.py` (numpy only; header lines 1-6):
1. Onset envelope: log-mel spectral flux of the drums stem (or the mix), plus 0.35 × the bass stem's flux when stems
   exist (`engine/analyze.py:136-145`).
2. Tempo: windowed autocorrelation with a log-tempo prior centred at 125 bpm (range 50-220). A bpm hint can come from
   the file name, e.g. "174 Wraith ..." (`bpm_hint_from_name`).
3. Beats: an Ellis-2007 dynamic-programming beat tracker (`dp_beats`, tightness 100).
4. If steadiness < 0.02, a STEADY grid fit (fine bpm and phase search, snapped to a whole bpm). Otherwise TRACKED beats
   with a local tempo curve (least-squares lines through 16-beat windows).
5. Downbeat phase from evidence (`downbeat_phase`): kick onsets (weight 1.0), bass onsets (0.8), harmonic change (0.7),
   snare (-0.6, the backbeat) and energy jumps.
6. Cross-check with **Beat This!** (CPJKU's neural beat and downbeat tracker, MIT), run on the mix and the drums stem.
   `engine/tempomap.py` builds a tempo map: parts of constant tempo with their own time signatures, octave fixes
   (blast beats tracked at 2×), and MIDI tempo-map import.

Sections (`engine/structure.py`): self-similarity novelty plus energy jumps, snapped to 4- and 8-bar phrases. Labels are
Intro, Build, Drop, Break, Verse, Groove, Main and Outro, with `drop_start`.

Channels (`engine/channels.py`): HITS envelopes (kick 30-150 Hz, snare 180-2500 Hz, hats 7-20 kHz). Each hit is 1.0 on
the frame containing it, then decays as `s*exp(-4k/rel_f)` over `release` (0.2 s by default) (`hit_envelope` 263-288).
- `kick_acc`: running total, +strength per hit, eased over 0.15 s (`accumulate` 291-302).
- `beat`: continuous beat count, 0 at the first downbeat.
- `beat_pulse`: `(1 - j/(0.6*T*fps))^2` after each beat.
- `bar_pulse`: the same over one beat, after each bar line.
- `bar`: continuous bar count (`beat_channels` 333-369).
- `intensity` (0..1) and `feel` (0.5, 1 or 2): `engine/feel.py` (drum hit rate, onsets, loudness, brightness, bass,
  section energy; weights `WEIGHTS` line 71; tiers below 0.36 calm, below 0.66 mid, else high).

### 3.5 Recommendation for Chimera3D's timing input

Accept, in order of preference:
1. Mixxer's `analysis.json` `beats` dict, so the pipeline stays compatible: `beat_times`, `beat0_index`,
   `beats_per_bar`, `downbeats`.
2. An explicit beat list and downbeat indices.
3. `--bpm` plus `--offset` (bar 1's time) and `--bpb`. Build a steady grid with
   `Grid.steady(bpm, bars, bpb, fps)` or `beats_for([], [], bpb, t0, t1, steady=(offset, bpm))`.

The BPM presets then need nothing else. Only implement onset input if Drum Cam or the Eduard shake is ported.

---

## 4. (b) Core math of the BPM-camera engine

### 4.1 Frames, coordinate system, plan contract

- **Subject frame**: x points out of the subject's front, y to its left, z up, origin at the centre of the footprint on
  the floor. Azimuth `az` is in degrees from +X toward +Y, so 0 is in front and +90 is the subject's left. `TH0 = -90`
  (the subject's right side) and `TH1 = +90`.
- **Plan frames**: frame 1 is the grid's first beat (or `origin`). Frame `n + 1` is where a loop starts again.
  `state(f)` accepts fractional `f` and values outside 1..n (for motion blur).
- `Plan(code, grid, fps, n, state, cuts, hits, info)` (`beatloop.py:396-439`):
  - `state(f) -> (pos, view_direction, roll_deg, lens_mm)`;
  - `cuts`: sorted int frames where a new set-up starts;
  - `hits`: sorted `(frame rounded to 3 decimals, kind)`, where kind is `'cut' | 'snap' | 'whip' | 'roll' | 'kick' | 'rock' | 'jump'`;
  - `info`: pattern, steps, laps, loop_bars, pace, moves, loop_moves, jump, turns, setups, lengths, dirs, camera, and so on;
  - `frame_of(t)`, `beat_frames()`, `markers()` (`'bar.beat'` names on every beat);
  - `samples()`: every integer frame from 0 to n+1 (LINEAR), plus `f + 0.5` CONSTANT before each cut. This is the lab's
    own keying. Mixxer uses `key_times` instead (Section 13);
  - `to_dict()`.
- `build(code, grid, subject, fps=24, energy=1.0, origin=None, frames=None, **over)` (`beatloop.py:2030-2043`): copies the
  grid with origin and frames; takes the recipe from `RECIPES` (or `CAMERAS_ONLY`) and updates it with `over`; pops
  `pattern` and `camera`; calls the pattern; puts the camera into `plan.info['camera']`.

### 4.2 Subject framing (how the target and its size are used)

```python
class Subject:                                        # beatloop.py:328-347
    def __init__(self, size, d0=None, scale=None, machine=None, fill=0.8):
        L, W, H = (max(float(v), 0.05) for v in size)  # length along +X (its front), width, height
        R = 0.5 * math.sqrt(L * L + W * W + H * H)
        self.scale = float(scale) if scale else (1.0 if machine else max(0.05, R / 2.4))
        tz = min(1.0 * self.scale, 0.45 * H)
        self.T0 = (0.0, 0.0, tz)                       # the aim point
        self.h0 = tz                                    # the standard camera height
        if d0 is None:
            corners = [(x, y, z) for x in (-L / 2, L / 2) for y in (-W / 2, W / 2) for z in (0.0, H)]
            d0 = max(fit_distance(corners, 24.0, az, self.h0, self.T0, fill) for az in range(-90, 91, 10))
```

- **Mixxer's scale rule** (`bpm_subject`, `__init__.py:336-349`): `R = half the 3D diagonal`. `scale = R/1.6` if
  `R < 1.6`, `R/3.6` if `R > 3.6`, else 1.0. The review machines had R from 1.6 to 3.6 m and were framed at scale 1.
  `scale` multiplies every height `h`, aim offset `t`, centre offset `p` and lift in the looks.
- **`d0`, the standard distance**: the nearest distance at which the 8 box corners fit in 80 % of a 24 mm frame
  (36 mm wide sensor, 16:9), taking the worst azimuth over -90..+90 in 10° steps.
  `fit_distance(corners, lens, az, height, target, fill=0.8, aspect=16/9)` (`beatloop.py:350-381`) runs 60 bisection
  steps on `d` in [0.3, 400]. The camera is at `P = (d cos az, d sin az, height)`, with `fwd = normalize(target - P)`,
  `right = normalize((fwd.y, -fwd.x, 0))` and `up = right × fwd`. A distance is OK when every corner has
  `z = (c-P)·fwd > 0.05`, `|(c-P)·right / z| <= fill*18/lens` and `|(c-P)·up / z| <= fill*(18/lens)/aspect`.
- Computed examples: box (4.4, 1.7, 2.8) with Mixxer's rule gives scale 1.0, d0 7.691, T0 z 1.0. Box (1, 1, 1) gives
  scale 0.5413, d0 2.334, T0 z 0.45. Box (20, 20, 10) gives scale 4.1667, d0 31.37.
- **Look resolution**:

  ```python
  def _look(lk, subj):                                  # beatloop.py:384-392
      s = subj.scale
      d = subj.d0 * lk.get('d', 1.0)
      h = lk['h'] * s if 'h' in lk else subj.h0
      t = lk.get('t')
      tg = (t[0] * s, t[1] * s, t[2] * s) if t is not None else subj.T0
      p = lk.get('p', (0.0, 0.0))
      return d, h, lk.get('lens', 24.0), tg, lk.get('roll', 0.0), (p[0] * s, p[1] * s)
  ```

- `_lens_d(subj, d, lens) = subj.d0 * d * lens / 24`: the distance that frames the subject at `lens` the way `d × d0`
  does at 24 mm. Continuous patterns use it, so a long lens backs off.
- `_outline(subj, az, n=4)`: the distance from the centre to a rounded-box outline, a superellipse of power 4 with no
  kinks at the corners: `c = |cos a|/(L/2)`, `s = |sin a|/(W/2)`, `r = (c^4 + s^4)^(-1/4)`.
- `_hug(subj, az, gap) = _outline(subj, az) + gap * subj.d0`. This keeps a constant clearance from the subject's outline
  (used by the fisheye series).
- `_polar(az, d, h, px=0, py=0) = (px + d cos az, py + d sin az, h)`.
- In Mixxer the subject box is measured from the actual geometry (`sectioncams.fit_subject`, 1606-1670):
  - points are the evaluated vertices of the subject objects (up to 6000 per object), sampled at three frames;
  - the box is aligned to the subject's front heading, using the 0.5-99.5 percentiles for visualizers (so stray far
    vertices are ignored) and the full extent for objects;
  - sizes are quantised in 2 % steps;
  - `base` is the footprint centre at the lowest z; `heading` is the front direction;
  - the front is the orbit camera's side, or the object's -Y, or chosen from `FRONT_ITEMS`: `-Y` (default for objects), `+Y`, `+X`, `-X`.

### 4.3 Tempo rules (how motion ties to bpm, beats and bars)

```python
STEPS = (1, 2, 4)                       # beats between hits
SNAP_DEG = ((0.25, 30.0), (0.5, 40.0), (1.0, 70.0), (2.0, 90.0))   # snap size (deg) vs time to the next hit (s)
SNAP_W24 = ((0.25, 0.8), (0.5, 1.0), (1.0, 1.3), (2.0, 1.6))      # logistic width in 24-fps frames vs that gap
MIN_GAP = 0.3       # never a hit closer than this (s): above 200 bpm hit every 2nd beat
BEAT_PACE = 0.75    # shots this quick (pace, s) hit on every beat
CUT_GAP = 0.42      # cut on every beat down to this beat length (~143 bpm); quicker: every 2nd beat + a snap between
FILL_SCALE = 0.55   # size of those in-between snaps against a snap orbit's
K_IN, K_OUT = 4.5, 5.5
```

`interp(table, x)` is piecewise linear and clamped at the ends.
`snap_size(gap, scale=1) = interp(SNAP_DEG, gap)*scale` (degrees).
`snap_width(gap, scale=1) = interp(SNAP_W24, gap)/24*scale` (seconds). A snap lasts about 4 widths.
For example, at 128 bpm the gap is 0.469 s, giving 38.75° and a width of 0.0406 s.

**Energy → pace** (`feel`, line 126):

```python
def feel(pace, energy=1.0):
    e = max(0.0, min(1.5, float(energy)))
    return pace * 4.0 ** (1.0 - e)      # 1: own pace; 0.5: 2x slower (half as busy); 0: 4x; 1.5: 2x busier
```

Every preset that takes a pace uses `pace = 0.5` s, except M60-3 (1.0) and M60-2 (2.0). MB9 always uses 0.5 for its steps; slingshot and sky_drop have no pace.
Cycle and phrase lengths use `slower(target, energy) = target * 2^(1-e)` (line 1187).

**Steps per bar** (`pick_steps(grid, pace, options=STEPS, margin=0.1, min_gap=MIN_GAP, beat_pace=BEAT_PACE, hold_gap=None)`,
lines 280-313). This runs bar by bar with `B` = the bar's beat length and `cur` = the previous bar's pick.
- **Beat shots** (`pace <= 0.75`): take the first `s` in (1, 2, 4) with `s*B >= lim`. Here `lim` is:
  - `min(hold_gap, min_gap*0.95)` if `hold_gap` is set and `s == cur`;
  - otherwise `min_gap*(0.95 if s == cur else (1.05 if cur is not None and s < cur else 1.0))`. This is hysteresis:
    the pick never flips back and forth.

  If nothing qualifies, take 4.
- **Slower shots**: `cost(s) = |log2(s*B/pace)|`. Take the best `s` (ties go to the larger `s`). Keep `cur` if
  `cost(cur) <= cost(best) + 0.1`. Then raise `s` while `s*B < min_gap`.

**Events in a bar**: `bar_events(nb, s) = [k*s for k in range(nb) if k == 0 or k*s <= nb - s]`. Odd bars group as
2+3, 2+2+3 and so on. `step_events(grid, steps)` gives
`[(beat index, bar index, beats to the next event, is_downbeat)]` (line 316).

**Cut steps** (`cut_events(grid, pace, energy, cut_gap)`, line 634):
- `p = feel(pace, energy)`.
- `csteps = pick_steps(grid, p, min_gap=cut_gap, hold_gap=MIN_GAP)`. Cut every beat while the beat is at least
  `cut_gap` long. Once cutting every beat, keep doing so as the song speeds up, down to 0.3 s.
- `hsteps = pick_steps(grid, p) if p <= 0.75 else csteps`. These are hit steps; beats between cuts get "fill" snaps.

Returns `(csteps, step_events(csteps), hsteps, hit_beats)`.

**Laps per loop** (`_laps`, line 791): `k = max(1, round(speed * median_beat*4*loop_bars / 360))`, so the average angular
speed is close to `speed` (deg/s) at the grid's usual tempo. `per_beat = 360*k / (4*loop_bars)` degrees per beat. A bar
of `nb` beats turns `per_beat*nb`.

**Moves and cycles tiling the grid** (`schedule(grid, target, options=(8,16,32), margin=0.15)`, line 1160): moves start
on bar lines and are `o` beats long. Allowed options are `o < nb` with `nb % o == 0`, or `o >= nb` with `o % nb == 0`
when enough bars remain. Pick the one nearest `target` seconds at that bar's tempo (log2 cost); keep the previous length
unless another is clearly nearer (by `margin` octaves). `_Cycles.at(t) -> (index, phase 0..1, beats)`.

### 4.4 Motion primitives

1. **Logistic snap** (`sig`, line 109). `sig(x) = 1/(1 + e^-x)`, returning 1 for `x > 40` and 0 for `x < -40`.
   - A snap of `deg` at time `te` with width `w` contributes `deg*sig((t-te)/w)` inside cut set-ups.
   - In continuous orbits it contributes `deg*(sig((t-te)/w) - sig((T0-te)/w))`, so the angle at the grid start is
     exactly `az0`.
   - The snap is **centred on the beat**: half done at the beat, starting about 2 widths before it.
2. **The whip** (C-shot whip: O2b-4's "Inverse S"; lines 50-61):

   ```python
   _E_X, _M_X, _N0, _SWEEP0 = 7.0, 0.35, 89, 180.0
   _TAU = (1 - _M_X) / (2 * (_E_X - _M_X))     # 0.048872 of an 89-frame shot
   TAUF24 = _TAU * _N0                          # 4.3496 frames at 24 fps
   AW = _SWEEP0 * (_E_X - _M_X) * _TAU          # 58.5 deg in each whip beyond the drift
   WM24 = _SWEEP0 * _M_X / _N0                  # 0.70787 deg/frame
   WE24 = WM24 + AW / TAUF24                    # 14.1573 deg/frame on the cut frames
   TAU = TAUF24 / 24.0                          # 0.181234 s
   WM = WM24 * 24.0                             # 16.9888 deg/s drift between the whips
   WE = WE24 * 24.0                             # 339.775 deg/s on the cut frames
   ```

   A set-up whose last frame is `T` seconds after its first:

   ```python
   def setup_az(t, T, th0=0.0, w=WM, tau_in=TAU, tau_out=TAU):        # line 453
       out = tau_out * (math.exp(-(T - t) / tau_out) - math.exp(-T / tau_out)) if tau_out > 0 else 0.0
       return th0 + w * t + (WE - w) * (tau_in * (1 - math.exp(-t / tau_in)) + out)
   ```

   - The angular speed starts at WE (340°/s), decays exponentially with time constant `tau_in` to the middle speed `w`,
     then rises back to WE at the end with time constant `tau_out`.
   - `tau_out = 0` means no whip out: the set-up drifts into its cut.
   - `setup_sweep(T,...) = setup_az(T, T, 0, ...)`.
   - `wmid_for(T, sweep, tin, tout) = (sweep - WE*c)/(T - c)`, where
     `c = tin(1 - e^{-T/tin}) + tout(1 - e^{-T/tout})`.
   - Tight whips: `whip_taus(g_in, g_out) = (min(TAU, g_in/4.5), min(TAU, g_out/5.5))`. Here `g_in` is the time from
     the cut to the set-up's first event and `g_out` the time from its last event to its end. The whip into a cut
     builds late, and the whip out of a cut is over well before the next beat.
   - "Scaled" whips (`whips='scaled'`): `tau = TAU * (cut step duration)/ref_gap`, where `ref_gap` defaults to the pace
     (0.5 s). This keeps the wide, never-settling whips of the 240-bpm originals.
3. **Ease-out lunge** (line 1296): `ease_out(u, p) = 0` for `u <= 0`, 1 for `u >= 1`, else `1 - (1-u)^p`. It leaves at
   full speed and eases to a stop. A **kick** `(t0, A, D, p)` contributes `A*ease_out((t-t0)/D, p)`. `_Kicks`
   (1314-1349) sums all kicks (started kicks contribute A, minus the remaining part of active ones).
   - `speed(t) = Σ A p (1-u)^(p-1)/D`.
   - `env(t) = Σ (A/amax)*_env((t-t0)/D)`, where `_env(u, a=0.15) = S(min(1, u/a))*(1 - S(max(0, (u-a)/(1-a))))`,
     `S(x) = x²(3-2x)`, and `_env` is 0 outside (0, 1). This envelope drives side effects such as bank, dip, lean and
     lift: up within the first 15 % of the move, back to 0 at its end.
4. **Beat clock U(t)** (`_BeatClock(grid, steps, drift=0.2, settle=0.8, p=2.5, accent=1, accent_beats=None, periodic=True, accent_pos=0)`,
   1370-1409). This is a clock in beats that moves like a camera on the beat.
   - For each bar, weight each step event: `wt = gap_beats × accent`. The accent applies to the bar's accent beat,
     which is the last event at or before `accent_pos` (0 = downbeat, 3 = beat 4), and only if it is in
     `accent_beats` when that is given.
   - `norm = Σwt/nb`.
   - Each event becomes a kick `(t_event, (1-drift)*wt/norm, settle*(t_next_event - t_event), p)`.
   - `U(t) = drift*grid.beat(t) + K(t) - K(t0)`. U advances 1 beat per beat on average. A `drift` share runs evenly
     (the camera never quite stops); the rest lunges off each beat and settles within `settle` of the gap.
   - `speed(t)` is in beats per second.
5. **Kick orbit** (`_kick_orbit`, 1412): `steps = pick_steps(grid, feel(pace, energy))`, `k = _laps(speed, loop_bars)`,
   `per_beat = 360k/(4*loop_bars)`, `az(t) = az0 + per_beat*U(t)`.
6. **Hop** (`_Hops(grid, pos=3)`, 1025-1044): between beat `pos+1` (beat 4) and the next downbeat, `h = 4u(1-u)` with
   `u = (t - t_beat4)/(t_next - t_beat4)`; otherwise 0. It takes off and lands on beats.
7. **Flip on the 4s** (`_flip_kicks(grid, pos=3, settle=0.8, p=2.5)`, 1009-1022): the level alternates per bar
   1, 0, 1, 0, ... An odd bar count forces the last bar to 0, so the loop comes round down. Each change becomes a kick
   `(t_beat4, Δlevel, settle*(beat length), p)`.
8. **Loop copies** (`_periodic`, `_copies`, `_bumps`): every snap, kick or bump list is extended with copies shifted by
   ± the grid duration (bar indices ± the number of bars). Loops are then seamless, and a move crossing the loop point is
   continuous.
9. **Drift** (`_Drift`, 810-824): a steady rate per bar, integrated from the grid start; the end rates carry on past the
   ends.
10. **Monotone cubic** (`pchip`, 967-992): flat where the data turns and at both ends. `_track(keys, base)` takes keys
    over `m` in [0, 1] and pads them with `(-0.25, base), (0, base) ... (1, base), (1.25, base)`.
11. **Repeatable random** (`_rand(seed, j, k)`, 1433-1438): `x = (seed*7919 + j*104729 + k*1299709) % 2147483647`, then
    3× `x = x*48271 % 2147483647`, return `2x/2147483647 - 1`.

### 4.5 Whip-cut set-ups (`cut_shot`, lines 530-627). Used by beat_cuts, ping_pong, cut_and_snap and bar_cut

```text
input: setups = [dict(b=first beat, look=dict, dir=+1/-1, snaps=[beat], snap=[deg], snap_w=[s],
                      kicks=[(beat, deg, settle_beats, p, lift_m)], wmid=deg/s, tau=s, tau_out=s)]
n = frames;  fr(t) = 1 + (t - clock0)*fps
starts[i] = round(fr(grid.time(setups[i].b)));  if not wrap: starts[0] = 1
error if starts[i] <= starts[i-1] + 2  (set-ups under three frames apart)
for set-up i:  a0 = starts[i];  b0 = starts[i+1]-1  (last: n, or starts[0]-1+n when wrap)
               T = (b0 - a0)/fps                        # first to last frame
               snaps (ts=(fr(time(b)) - a0)/fps, deg, w);  kicks (ts, deg, D=max(1/fps, time(b+settle)-time(b)), p, lift)
               ev = all event times;  tin, tout = whip_taus(min(ev ∪ {T+1/fps}), (T+1/fps) - max(ev ∪ {0}))
               if 'tau' given: (min(tau,tin), min(tau,tout)) if ev else (tau, tau);  if 'tau_out' given: tout = tau_out
               w = wmid or WM
sweep_i = dir_i * (setup_sweep(T_i, w_i, tin_i, tout_i) + Σ snap deg + Σ kick deg)
az0s, J, turns = plan_az_cyclic(sweeps) if (cyclic or wrap) else plan_az0(sweeps)
state(f):  i = set-up holding floor(f)  (wrap: f < starts[0] -> last set-up at f + n;  f < 1 -> set-up 0)
           tr = (f - a0_i)/fps
           rel = setup_az(tr, T_i, 0, w_i, tin_i, tout_i) + Σ deg*sig((tr-ts)/w) + Σ deg*ease_out((tr-ts)/D, p)
           up  = Σ lift*ease_out((tr-ts)/D, p)
           az  = az0s[i] + dir_i * rel
           d, h, lens, tg, roll, (px,py) = _look(look_i);  if 'hug' in look: d = _hug(subj, az, look['hug'])
           pos = (px + d cos az, py + d sin az, h + up*scale);  view = tg - pos
cuts = starts[1:] (wrap: every start);  hits: 'cut' at cuts, 'snap' at a0 + ts*fps, 'kick' at a0 + ts*fps (wrap: folded into 1..n)
```

**Azimuth planning (cut rules).** Every cut jumps the same amount `J` forward round the subject, so no cut repeats the
view it came from.
- `plan_az0(sweeps, k=None, jump_range=(20,100))` (481-503):
  - `gaps = n-1`.
  - Candidates: `J(k) = (TH1 - TH0 + 360k - Σsweeps)/gaps` for `k = 0..top`, keeping only `J > 10`.
  - Prefer candidates inside `jump_range`; pick the one nearest its middle (60°).
  - Starts: `a = -90`; for each set-up, record `a`, then `a += sweep + J`. The first set-up starts at -90° and the last
    ends at +90° + 360k.
  - Any two cut shots therefore cut into each other: they start and end on the standard whip at -90/+90.
- `plan_az_cyclic` (506-527): `J = (360k - Σsweeps)/n`. The loop point is a cut like the others.

### 4.6 Looks (the set-ups' framings; lines 63-84, 1865-1875, 1941-1947)

Each look is applied on top of the standard framing.
- `d` is a multiple of `d0` (default 1).
- `h` is a height in metres × scale (default `h0`).
- `lens` is in mm (default 24).
- `t` is the aim point in metres × scale (default `T0`).
- `roll` is in degrees.
- `hug` is a gap to the outline as a multiple of `d0`; it overrides `d`.

| Look | h | d | lens | t (aim) | roll | Note |
|---|---|---|---|---|---|---|
| STD | h0 | 1 | 24 | T0 | 0 | the C shots' standard framing (first and last set-up) |
| SIDE_HI | 1.8 | 0.9 | 20 | T0 | 0 | |
| TOP | 4.6 | 0.55 | 22 | (0,0,0.25) | 0 | near top-down |
| FLOOR | 0.22 | 0.9 | 18 | (0,0,0.7) | 0 | worm's eye |
| HIGH34 | 2.8 | 1.0 | 22 | (0,0,0.4) | 0 | high three-quarter |
| LONG | 1.3 | 1.65 | 38 | T0 | 0 | long lens |
| DUTCH | 0.6 | 0.66 | 16 | T0 | 16 | |
| DUTCH2 | 2.2 | 0.8 | 18 | (0,0,0.5) | -14 | high Dutch |
| CLOSE | 0.9 | 0.62 | 18 | (0.3,0,0.6) | 0 | |
| WIDE | 3.0 | 1.05 | 22 | (0,0,0.6) | 0 | |
| HERO | 0.4 | 0.78 | 16 | (0,0,0.95) | 0 | low, looking up |
| OVER | 3.8 | 0.7 | 20 | (0,0,0.35) | 0 | high over the top |
| FE_STD | 0.62 | hug 0.16 | (24) | T0 | 0 | fisheye standard |
| FE_LOW | 0.24 | hug 0.12 | | (0,0,0.8) | 0 | |
| FE_UP | 0.12 | hug 0.1 | | (0,0,1.3) | 0 | |
| FE_CORNER | 0.9 | hug 0.08 | | (0.3,0,0.7) | 0 | |
| FE_TOP | 3.1 | d 0.22 | | (0,0,0.3) | 0 | (not in a list) |
| FE_HIGH | 2.0 | hug 0.14 | | (0,0,0.5) | 0 | |
| FE_DUTCH | 0.5 | hug 0.1 | | T0 | 14 | |
| FE_SIDE | 1.2 | hug 0.12 | | T0 | 0 | |

Look lists:
- `LOW = [FLOOR, HERO, CLOSE, DUTCH]`
- `HIGH = [OVER, TOP, HIGH34, WIDE, SIDE_HI, DUTCH2]`
- `MIX = [HIGH34, FLOOR, DUTCH, CLOSE, OVER, LONG, HERO, DUTCH2, SIDE_HI, TOP, WIDE]` (the default)
- `FLAT = [dict(h=1.0), dict(h=1.6, d=0.9, lens=22), dict(h=0.7, d=0.75, lens=18), dict(h=2.2, d=1.0, lens=22, t=(0,0,0.4)), dict(h=1.2, d=1.3, lens=30), dict(h=0.5, d=0.85, lens=18, t=(0,0,0.7))]`
- `M240_3_LOOKS = [HIGH34, FLOOR, LONG, CLOSE, TOP, DUTCH, SIDE_HI, WIDE, FLOOR, DUTCH2, HIGH34, CLOSE, LONG, TOP]`
- `M120_14_LOOKS = [HIGH34, FLOOR, LONG, CLOSE, OVER, DUTCH, HERO, SIDE_HI, DUTCH2, FLOOR, TOP, CLOSE, WIDE, LONG]`
- `M60_3_LOOKS = [HIGH34, FLOOR, LONG, CLOSE, TOP, DUTCH]`
- `M60_2_LOOKS = [FLOOR, DUTCH2]`
- `M240_9_LOOKS = [HIGH34, FLOOR, DUTCH, CLOSE, OVER, LONG, HERO, DUTCH2, SIDE_HI, FLOOR, TOP, CLOSE, HIGH34]`
- `MB5_LOOKS = [HERO, HIGH34, DUTCH, FLOOR, OVER, CLOSE, LONG, DUTCH2, SIDE_HI, FLOOR, TOP, CLOSE, WIDE, HERO]` (unused)
- `MB7_LOOKS = [FLOOR, HIGH34, DUTCH, HERO, OVER, CLOSE, DUTCH2, LONG, SIDE_HI, TOP, WIDE]`
- `FE_CUT_LOOKS = [FE_LOW, FE_HIGH, FE_UP, FE_CORNER, FE_SIDE, FE_DUTCH]`

Field of view from lens (36 mm sensor width, `sensor_fit` HORIZONTAL): `fov_h = 2*atan(18/lens)` and
`fov_v = 2*atan(18/lens/aspect)`. Values (computed, h/v at 16:9):

| Lens (mm) | fov_h | fov_v |
|---|---|---|
| 14 | 104.25° | 71.75° |
| 16 | 96.73° | 64.65° |
| 18 | 90.00° | 58.72° |
| 20 | 83.97° | 53.70° |
| 22 | 78.58° | 49.43° |
| 24 | 73.74° | 45.75° |
| 28 | 65.47° | 39.76° |
| 35 | 54.43° | 32.27° |
| 38 | 50.69° | 29.84° |
| 50 | 39.60° | 22.90° |

---

## 5. (b) The 21 patterns, one by one

Shared defaults: `fps=24`, `energy=1`. The `pace` default is 0.5. "Hits" are what `plan.hits` gets. "Codes" lists the
presets that use the pattern, with their overrides from `RECIPES` (`beatloop.py:1951-2009`).

### 5.1 `beat_cuts`: a whip cut on every step, always forward (lines 667-691)

Signature: `pace=0.5, looks=MIX, wmid=None, long_wmid=None, k=None, fill=True, cut_gap=0.42, whips='tight', ref_gap=None, std=None`.

1. `steps, ev, hsteps, hits = cut_events(grid, pace, energy, cut_gap)`.
2. Set-up `i` starts at `ev[i].b` with look `std` (STD by default) for the first and last set-ups, and
   `mids = looks cycled in order` for the rest. `dir = +1`.
3. `wmid` if given. With `whips='scaled'`: `tau = TAU*(time(b+gap) - time(b))/(ref_gap or pace)`.
4. With `fill`: every hit beat strictly between two cuts gets a snap in the set-up's direction, of size
   `snap_size(gap_to_next_mark, 0.55)` and width `snap_width(gap)` (`_fills`, 646-658).
5. `cut_shot(..., k)` with the standard planning (first set-up at -90, last ending at +90).

Hits: `cut` and `snap`.

Codes:
- **M240-3**: `looks=M240_3_LOOKS, whips='scaled', cut_gap=0.3`. Cuts every beat up to 200 bpm, with wide whips.
- **M60-3**: `looks=M60_3_LOOKS, pace=1.0`. A cut about every second: every 2 beats at 85 and 128 bpm, every bar at 174.
- **M60-2**: `looks=M60_2_LOOKS, pace=2.0, wmid=24.0`. One cut per bar at these tempos.
- **MF2**: `looks=FE_CUT_LOOKS, std=FE_STD, cut_gap=0.3, camera=FISHEYE`.
- CAMERAS_ONLY **M120-18**: `looks=M120_14_LOOKS`.

Computed at 128 bpm over 4 bars (180 frames): M240-3 gets 15 cuts (frames 12, 24, 35, 46, 57, 68, ...), 16 set-ups and
J = 64.8° per cut. M60-3 gets 7 cuts; M60-2 gets 3.

### 5.2 `ping_pong`: every set-up whips the other way round (lines 694-737)

Signature: `pace=0.5, looks=MIX, plus=None, minus=None, roll=None, k=None, fill=True, cut_gap=0.42, whips='tight', ref_gap=None, cyclic=False, std=None`.

1. `cut_events` as in 5.1.
2. If not `cyclic`, `_pp_merge`: drop `ev[1]` (the first set-up runs two steps); if the count is still even, drop the last.
3. `dir = +1` for even `i`, -1 for odd `i`.
4. Looks:
   - the first set-up, and the last one unless `cyclic`, use `std`;
   - otherwise forward set-ups (`dir > 0`) take `plus[ip % len]` and backward ones take `minus[im % len]` when those
     lists are given;
   - else `looks[(i-1) % len]`.
5. `roll`: `look.roll = roll*dir` (tilting toward the whip; a pendulum), 0 on the std set-ups.
6. Fills as in 5.1, then `cut_shot(cyclic=cyclic)`.

Codes:
- **M240-9**: `looks=M240_9_LOOKS, whips='scaled', fill=False`. Every second beat above about 143 bpm, nothing between.
  Turned down at 174.
- **MB8**: `looks=MIX, plus=[OVER, HIGH34, TOP, DUTCH2], minus=[FLOOR, HERO, DUTCH], cyclic=True, cut_gap=0.3`. A
  see-saw: high whipping forward, low whipping back; a cut every beat up to 200 bpm.
- **MB8h**: as MB8 with `cut_gap=0.42, fill=False` (half time above about 143 bpm).
- **MF3**: `looks=FE_CUT_LOOKS, plus=[FE_HIGH, FE_CORNER, FE_SIDE], minus=[FE_UP, FE_LOW, FE_DUTCH], std=FE_STD, cyclic=True, cut_gap=0.3, camera=FISHEYE`.
- CAMERAS_ONLY **M240-37**: `looks=FLAT, roll=16.0`.

### 5.3 `bar_cut`: "1, 2, 3, cut" (lines 761-787)

Signature: `looks=MIX, cut_beat=3, kicks=(0.5, 0.75, 1.0), kick_scale=0.6, settle=0.85, p=2.2, lift=0.1, wmid=14.4, k=None, jump_range=(50,130), out_whip=True`.

For every bar `i` with first beat `b0` and `nb` beats:
- the cut beat is `cb = b0 + min(cut_beat, nb-1)` (beat 4);
- the set-up runs from this bar's beat 4 to the next bar's beat 4, with look `looks[i % len]`, `dir +1` and `wmid`;
- it carries kicks on the next bar's beats `j = 0..min(cut_beat, nnb-1)-1`: `(b, snap_size(gap, kick_scale)*kicks[j], settle, p, lift)`.
  Each kick is bigger than the last; `lift` is metres up (× scale).
- if `out_whip` is False, `tau_out = 0`: the third kick settles, the camera holds, and the cut comes out of the hold.

Then `cut_shot(wrap=True, jump_range)`. The loop point (frame 1, the downbeat) is inside a set-up.

Codes: **MB7**: `looks=MB7_LOOKS, out_whip=False, wmid=6.0 (0.25*24), settle=0.7, p=2.5`. Hits: `kick` ×3 and `cut` per
bar. Turned down at 128 and 174.

### 5.4 `cut_and_snap`: unused by the catalogue (lines 740-758)

A whip cut on every second step (`wmid = 14.4`) and a snap on the step between, sized `snap_size(gap, 0.75)`.

### 5.5 `snap_orbit`: snaps round on every step, drifts between (lines 827-920)

Signature: `pace=0.5, speed=100, loop_bars=4, h=1.0, lens=24, d=1.0, snap_scale=1.0, width_scale=1.0, drift=(4,45), height=None, periodic=True, az0=-90, hug=None, accent=1.0`.

```text
steps = pick_steps(grid, feel(pace, energy));  k = _laps(grid, speed, loop_bars);  per_beat = 360k/(4*loop_bars)
for each bar i (D = bar seconds, B = beat seconds, pos = bar_events(nb, steps[i])):
    R = per_beat*nb                                   # degrees this bar must turn (loop closes on whole laps)
    p4 = last event position <= 3                     # beat 4's event
    size_j = snap_size(gap_j_seconds, snap_scale) * (accent if p_j == p4 and height kind == 'steps4' else 1)
    width_j = snap_width(gap_j_seconds, width_scale)
    dr = (R - Σsize)/D ;  if dr outside drift=(4, 45) deg/s: dr = clamp(dr); scale sizes by (R - dr*D)/Σsize
    events += (time, size, width, bar, is_downbeat);  cranes += beat-4 events
az(t) = az0 + Drift(t) + Σ_events∪periodic copies deg*(sig((t-te)/w) - sig((T0-te)/w))
height: None -> h*scale
        ('rise', lo, hi): u = 0.5 - 0.5 cos(2π bar_pos/loop_bars)
        ('steps', lo, hi): u = clamp(Σ sg*sig((t-te)/w)) over downbeat snaps; sg = +1 on even bars, -1 on odd   (cranes on each downbeat)
        ('steps4', lo, hi): the same on beat-4 snaps (an odd bar count skips the last bar's), plus copies shifted +duration
        z = (lo + (hi-lo)*u)*scale
radius: hug -> _hug(subj, az, g0 + (g1-g0)*u)  (hug may be (gap low, gap high)) else d0*d
target: T0, plus +0.25*scale*(1-u) in z for 'steps'/'steps4' (aim a little higher while low);  roll 0;  lens
```

Hits: `snap` on every step.

Codes:
- **MB2**: `height=('steps', 0.35, 3.0), lens=20, d=0.95`. Cranes from 0.35 m to 3 m on alternate downbeats.
- **MF14**: `hug=(0.24, 0.12), height=('steps4', 0.3, 1.9), accent=1.6, lens=24, camera=FISHEYE`.
- CAMERAS_ONLY **M120-19**: `h=1.2`.

### 5.6 `whip_orbit`: one continuous orbit whose speed peaks on every step (lines 923-963)

Signature: `pace=0.5, speed=130, loop_bars=4, a=0.7, h=1.0, lens=24, d=1.0, weave=None, az0=-90`.

```text
ev = step_events(pick_steps(grid, feel(pace, energy)));  k = _laps(speed, loop_bars);  per_beat = 360k/(4 loop_bars)
segment j starts at beat seg_b[j], g = gap (beats), seg_c = cumulative per_beat*g
az(b) = az0 + seg_c[j] + per_beat*(v + g*a/(2π)*sin(2π v/g)),   v = b - seg_b[j]   (b < 0: the first segment's formula)
-> speed = per_beat*(1 + a cos(2π v/g)): (1+a)x average on each step, (1-a)x between
weave = (dc, hc, dw, hw): u = 0.5 - 0.5 cos(π bar_pos(b))   (close and high on even bars, wide and low on odd ones)
        d = d0*(dc + (dw-dc)u),  h = (hc + (hw-hc)u)*scale       else d = d0*d, h = h*scale
target T0, roll 0, lens
```

Hits: `whip` per step.

Codes:
- **M240-4**: `loop_bars=8`.
- **MB3**: `weave=(0.72, 2.0, 1.0, 0.5)`.

### 5.7 `low_close`: C15-10's seamless loop (lines 1047-1156)

Signature: `pace=0.5, speed=135, loop_bars=4, h=0.3, d=0.62, lens=18, tilt=0.6, bob=0.14, snap_scale=0.9, width_scale=1.3, edge=0.25, quick=0.4, rock=None, fast_rock='13', hug=None`.

```text
B = median beat;  fast = B < quick (0.4 s, about 150 bpm and up)
steady = fast or rock or hug;  mode = rock or (fast_rock if fast else 'wave')
tw_in, tw_out = (min(TAU, B/4.5), min(TAU, B/5.5)) if fast else (TAU, TAU)
per loop (loop_bars bars, ta..tb, T = tb - ta, Tl = T - 1/fps):
   snaps on every step strictly inside (not the loop's first downbeat): (t, snap_size(g, 0.9), snap_width(g, 1.3))
   kk = max(1, round(speed*T/360));  need = 360kk - WE/fps
   w = wmid_for(Tl, need - Σsnaps, tw_in, tw_out);  if w < 7.2 deg/s: shrink snaps (factor >= 0.2) so w = 7.2
az(t) = -90 + 360*turns_before + setup_az(t - ta, Tl, 0, w, tw_in, tw_out) + Σ deg*sig((t-te)/wd)
   (each loop starts on the C-shot whip out of the last one: the loop whip on the downbeat)
framing: steady -> r = d0*d, z = h*scale, lens
         else eased with pchip tracks over m = (tr - edge)/((Tl - edge) - edge):
              h0 -> h*scale (m 0.12..0.88) -> h0;  1 -> d -> 1;  24 mm -> lens -> 24
rock value wv:  'wave': wv = sin(2π u/nb), u = beats into the bar (up on beat 2, down on beat 4)
                '13': kicks +1 on beat 1 and -1 on beat 3 (settle 0.8 beat, p 2.5): wv = 0.6(2 clamp(V - v0, 0, 1) - 1) + 0.15
                '4s': _flip_kicks(beat 4): same mapping;  'hop': wv = 0.6(2 Hop(t) - 1) + 0.15
hug -> r = _hug(subj, az, hug)
pos = (r cos az, r sin az, max(0.12*scale, z - bob*scale*wv));  target = T0 + (0, 0, tilt*scale*wv);  roll 0
```

Hits: `whip` at each loop start, `snap`s, and `rock` on beat 4 for '4s' and 'hop'.

Codes:
- **C15-10**: `fast_rock='hop'`.
- **MB6**: `h=0.5, d=0.62, lens=20, tilt=1.1, bob=0.22, fast_rock='hop'`. Turned down at 174.
- **MF9**: `rock='4s', hug=0.12, h=0.25, tilt=1.0, bob=0.1, lens=24, camera=FISHEYE`.

### 5.8 `float_lens`: MB9 Handheld Float (lines 1441-1477)

Signature: `az=-38, d=0.78, h=1.15, lens=50, pan=3.0, tilt=1.5, roll=3.5, push=0.05, nod=1.9, sway=2.4, drift=0.12, settle=0.6, p=3.0, loop_bars=4, seed=7`.

```text
k = 0.5 + 0.5*clamp(energy, 0, 1.5);  D = _lens_d(subj, d, lens);  steps = pick_steps(grid, 0.5)
U = _BeatClock(grid, steps, drift=0.12, settle=0.6, p=3.0);  nl = 4*loop_bars poses, j = 0..nl-1, down = j % 4 == 0:
   pan_j  = k*(pan*rand(seed,j,0) + sway*sin(2π j/nl))
   tilt_j = k*(tilt*rand(seed,j,1) - (nod if down else 0))
   roll_j = k*roll*(0.65*(+1 if j odd else -1) + 0.35*rand(seed,j,2))
   push_j = k*push*(1 if down else 0.25*rand(seed,j,3))
pose(u): j = floor(u), f = u - j: lerp(poses[(j-1)%nl], poses[j%nl], f)   (the move leaving on beat j heads for pose j)
pos = polar(az, D(1-push), h*scale);  aim = az + 180 + pan;  el = atan2(T0z - pos.z, D(1-push)) + tilt
target = pos + D(1-push)*(cos el cos aim, cos el sin aim, sin el);  roll = roll_j;  lens 50
```

Hits: `snap` per step.

### 5.9 `tick_orbit`: MB10 Tick Orbit (lines 1480-1521)

Signature: `pace=0.5, phrase=5.5, sweep=70, az=-58, d=1.0, h=1.35, lens=35, drift=1.5`.

- Phrases come from `schedule(grid, slower(phrase, energy))` (8, 16 or 32 beats).
- On every step event, a tick of `clamp(sweep/ticks_in_phrase, 3, 9)` degrees, + in even phrases and - in odd ones,
  with width `snap_width(g, 0.7)`.
- Drift is ±1.5°/s, alternating per phrase.
- The start angle is centred: `az_s = az - (Σ first-phrase ticks + drift*dur0)/2`.
- `az(t) = az_s + D(t) + Σ deg*(sig((t-te)/w) - sig((T0-te)/w))`, with copies of the bumps one grid length either side.
- Camera `polar(az, _lens_d(d=1, 35 mm), 1.35*scale)`, target T0, roll 0, lens 35. Hits: `snap`.

### 5.10 `tick_circle`: MB21 (and MF13) (lines 1524-1560)

Signature: `pace=0.5, loop_bars=8, laps=1, az=-58, d=1.0, h=1.35, lens=35, drift=1.5, width=0.7, periodic=True, accent=1.0, accent_pos=3, hug=None, aim=1.0`.

- Per loop of `loop_bars` bars: the tick size is `(360*laps*nbar/loop_bars - drift*Tl)/Σweights`, where the weight is
  `accent` on each bar's beat-4 event and 1 elsewhere.
- `az(t) = az + drift(t - T0) + Σ deg*(sig - sig0)`.
- Radius is `_hug(subj, a, hug)` or `_lens_d(d, lens)`. Target is T0 with z × `aim`.

Codes:
- **MB21**: defaults (a full circle every 8 bars).
- **MF13**: `hug=0.22, h=0.9, accent=2.0, accent_pos=3, loop_bars=4, lens=24, camera=FISHEYE`.

### 5.11 `slide`, `phrase_move`, `sway`: unused by the catalogue (lines 1563-1613)

- `slide`: a long lens (60 mm) slides along the side, `x = travel*L*(2*_ease(i, ph) - 1)`, where
  `_ease(i, ph) = 0.5 - 0.5 cos(π(i + ph))`. The aim follows 25 %.
- `phrase_move(a, b)`: eases between two looks `{az, d, h, aim}` over one phrase and back over the next.
- `sway`: `az + amp*u` with `u = 2*_ease - 1`, `amp = 30`, and the height rising `0.4*u²` at the ends. Cycles come from
  `schedule(grid, slower(3.0, energy), options=(4, 8, 16))`.

### 5.12 `slingshot`: MB15 (and MF11) (lines 1619-1659)

Signature: `turn=270, wind=22, drift=8, bank=24, dip=0.8, h=1.5, d=1.0, lens=22, push=(0.68, 0.32), settle=0.85, launch_p=2.2, wind_p=2.0, az0=-90, periodic=True, hug=None, aim=1.0`.

```text
per bar (b0, nb):  W = turn + wind - drift*bar_seconds
   launches: beat k = 0, 1 (k < max(1, nb-1)): kick (t_k, W*push[k], settle*(beat length), launch_p)   # 68 % on the downbeat, 32 % on beat 2
   wind:     last beat: kick (t_last, -wind, its full beat length, wind_p)      # winds back, stops right on the downbeat
   bank:     (downbeat, +1, 0.18*beat, 2.0) and (beat 3, -1, settle*beat, 2.0)  # snaps into a bank, levels on beat 3
az(t) = az0 + drift*(t - T0) + L(t) - L(T0) + Wind(t) - Wind(T0)      # net 270 deg per bar: 4 bars = 3 whole laps
e = clamp(Bank(t) - Bank(T0), 0, 1)
dist = _hug(subj, az, hug[0] + (hug[1]-hug[0])e) if hug else _lens_d(subj, d - 0.1e, lens)
pos = polar(az, dist, (h - dip*e)*scale);  target T0 (z × aim);  roll = bank*e;  lens
```

Hits: `whip` at the launches and `snap` at the winds.

Codes:
- **MB15**: defaults.
- **MF11**: `hug=(0.25, 0.14), h=1.0, dip=0.6, bank=24, lens=24, camera=FISHEYE`.

### 5.13 `barrel_orbit`: MB16b (and MF7b) (lines 1662-1713)

Signature: `pace=0.5, speed=140, loop_bars=4, every=3.0, roll_beats=None, roll_s=0.7, h=1.25, rise=0.5, d=0.95, lens=22, drift=0.3, settle=0.85, p=2.2, roll_p=3.0, periodic=True, roll_steps=None, roll_every=2, roll_settle=0.8, roll_on=None, accent=1.0, accent_pos=0, hug=None, aim=1.0`.

```text
az(t) = _kick_orbit(grid, energy, pace, speed=140, loop_bars=4, drift=0.3, settle=0.85, p=2.2, accent, accent_pos)
rolls:
  roll_steps (MB16b: 8, roll_every 2): a roll starts every roll_every bars; each of its roll_steps beats pushes 360/roll_steps deg:
      kick (t_beat, 45, roll_settle*(beat length), roll_p=3.0);  rise *= 0.5          # never level: 360 deg every 2 bars
  roll_on == '4s': a whole 360 roll on every beat 4: (t4, 360, roll_settle*(t_next - t4), roll_p)
  default: moves = schedule(grid, slower(every=3.0, energy), options=(4, 8)); per move a 360 roll lasting
      nbt = roll_beats or argmin over m in {1, 2} of |log2(m*B/roll_s)|:  (t0, 360, settle*(t(b+nbt) - t0), roll_p)
R = _Kicks(rolls + copies);  roll(t) = R(t) - R(T0)   # unbounded: 0 -> 720 deg over 4 bars for MB16b
pos = polar(az, _hug(az, hug) or _lens_d(d=0.95, 22 mm), (h + rise*R.env(t))*scale)   # lifts through each roll step
target T0 (× aim);  lens
```

Hits: `whip` per step and `roll` per roll kick.

Codes:
- **MB16b**: `roll_steps=8, roll_every=2`.
- **MF7b**: `roll_steps=8, roll_every=2, hug=0.26, h=0.9, speed=110, lens=24, camera=FISHEYE`.

### 5.14 `spiral_dive`: MB17 (and MF10) (lines 1716-1747)

Signature: `pace=0.5, speed=150, loop_bars=4, high_d=0.62, low=0.35, d_high=0.85, d_low=0.62, bank=20, lens=22, drift=0.12, settle=0.7, p=2.5, accent=1.5, accent_pos=0, hug=None, over=0.3, tilt=25`.

```text
az(t), U = _kick_orbit(..., speed=150, drift=0.12, settle=0.7, p=2.5, accent=1.5 on the downbeat (or accent_pos))
hn = 0.5 + 0.5 cos(2π U(t)/(4*loop_bars))          # 1 = top at the loop start, 0 = bottom mid-loop
high = high_d*d0/scale
no hug: pos = polar(az, _lens_d(d_low + (d_high-d_low)*hn, lens), (low + (high-low)*hn)*scale)
hug:    h_top = H + over*d0;  r_top = (h_top - T0z)*tan(tilt);  r_low = _hug(subj, az, hug)
        r = r_low + (r_top - r_low)*hn²;  z = low*scale + (h_top - low*scale)*(1 - (1-hn)²)  # climbs out wide first
target T0;  roll = bank*(1 - hn)  (rolls into the spin as it gets low);  lens
```

Hits: `whip` per step.

Codes:
- **MB17**: defaults.
- **MF10**: `hug=0.14, low=0.3, over=0.3, tilt=25, accent=1.6, accent_pos=3, bank=20, lens=24, camera=FISHEYE`.

### 5.15 `yoyo`: MB18 (and MF12) (lines 1750-1782)

Signature: `pace=0.5, speed=110, loop_bars=4, near=0.8, far=1.2, h_near=0.85, h_far_d=0.38, lens=24, drift=0.3, settle=0.85, p=2.2, out_beats=2, out_p=2.5, in_p=2.0, periodic=True, hug=None`.

```text
az(t) = _kick_orbit(..., speed=110, drift=0.3, settle=0.85, p=2.2)
per bar: out kick (downbeat, +1, time to beat (out_beats+1)=3, out_p 2.5);  in kick (last beat, -1, its beat length, in_p 2.0)
y = clamp(Y(t) - Y(T0), 0, 1);  h_far = h_far_d*d0/scale
no hug: wide = (|L sin a| + |W cos a|)/max(L, W)   (1 side-on, small end-on: blasts out less end-on)
        dist = _lens_d(near + (far-near)*y*clamp(wide, 0.45, 1), lens)
hug:    dist = _hug(subj, az, hug[0] + (hug[1]-hug[0])*y)
pos = polar(az, dist, (h_near + (h_far-h_near)*y)*scale);  target = (T0x, T0y, T0z*(1 - 0.15y));  roll 0
```

Hits: `whip` per downbeat.

Codes:
- **MB18**: defaults. Turned down at 85.
- **MF12**: `hug=(0.08, 0.28), h_near=0.5, h_far_d=0.38, lens=24, camera=FISHEYE`.

### 5.16 `sky_drop`: MB19 (and MF6) (lines 1785-1829)

Signature: `cycle=2.8, low=0.4, high_d=0.55, near=0.7, far=1.15, bank=16, lens=20, az0=-90, drift=0.25, settle=0.85, p=2.2, accent=2.4, hug=False, jumps=None`.

```text
moves = schedule(grid, slower(2.8, energy), options=(4, 8))      # a lap every 1 or 2 bars
jumps None: U = _BeatClock(grid, every beat, drift=0.25, settle=0.85, p=2.2, accent=2.4, accent_beats=move starts)
jumps '4s': U = _BeatClock(..., accent_pos=3);  Y = _Kicks(_flip_kicks(grid, 3, settle, p))  # up on one bar's beat 4, down on the next's
u = U(t) -> lap i, phase ph = (u - move_start_i)/move_beats_i  (before 0 / after the end: extrapolated)
az = az0 + 360*(i + ph)
y = sin²(π ph)   ('4s': clamp(Y(t) - Y(T0), 0, 1))
dist = _hug(subj, az, near + (far-near)y) if hug else _lens_d(near + (far-near)y, lens)
pos = polar(az, dist, (low + (high_d*d0/scale - low)*y)*scale);  target T0;  roll = bank*(1-y);  lens
```

Hits: `whip` at each lap start ('4s': `jump` on every beat 4).

Codes:
- **MB19**: defaults.
- **MF6**: `low=0.3, high_d=0.42, near=0.18, far=0.32, bank=18, hug=True, lens=24, jumps='4s', camera=FISHEYE`.

### 5.17 `pendulum`: MB20 (and MF5) (lines 1832-1858)

Signature: `pace=0.5, az=-45, amp=62, amp_ref=0.47, amp_lim=(38, 75), bank=24, low=0.55, high=2.1, near=0.82, far=1.05, lens=20, drift=0.12, settle=0.8, p=2.2, snap=0.6, hug=False, aim=1.0`.

```text
U = _BeatClock(grid, pick_steps(feel(pace, energy)), drift=0.12, settle=0.8, p=2.2)
A = clamp(amp*median_beat/amp_ref, 38, 75)            # wider swing when beats are longer
fr = U - floor(U);  tri = (1 - 2fr)*(+1 if floor(U) even else -1)
x = (1 - snap)*cos(π U) + snap*tri                     # +-1 at the ends on the beats, 0 in the middle
uu = x²;  a = az + A*x
dist = _hug(subj, a, near + (far-near)uu) if hug else _lens_d(near + (far-near)uu, lens)
pos = polar(a, dist, (low + (high-low)*uu)*scale)      # high at the ends, low through the middle
target T0 (× aim);  roll = -bank*sin(π U)              # banked through the middle, the sign alternating
```

Hits: `whip` per step. A is about 61.8° at 128 bpm and 45.3° at 174 (computed).

Codes:
- **MB20**: defaults.
- **MF5**: `az=0, amp=60, low=0.2, high=0.6, near=0.22, far=0.3, bank=10, hug=True, aim=1.2, lens=24, camera=FISHEYE`.

### 5.18 `fisheye_orbit`: MF1 (and MF8) (lines 1878-1902)

Signature: `pace=0.5, speed=110, loop_bars=4, h=0.42, gap=0.3, lens=24, drift=0.15, settle=0.8, p=2.4, lean=9, aim=0.9, ollie=None, ollie_gap=None, accent=1.0, accent_pos=3`.

```text
az(t), U = _kick_orbit(..., speed=110, drift=0.15, settle=0.8, p=2.4, accent, accent_pos=3)
hop = Hop(t) (beat 4 -> next downbeat) if ollie else 0
g = gap + (ollie_gap - gap)*hop;  z = h*scale + ollie*H*hop
pos = polar(az, _hug(subj, az, g), z);  target = (T0x, T0y, T0z*aim);  roll = -lean*U.K.env(t)  (leans into each lunge)
```

Hits: `whip` per step; with ollie, `jump` replaces beat 4's whip.

Codes:
- **MF1**: defaults.
- **MF8**: `ollie=1.1, ollie_gap=0.35, accent=1.8, accent_pos=3`.

Both use `camera=FISHEYE`.

### 5.19 `top_spin`: MF4 (lines 1905-1931)

Signature: `pace=0.5, turn_bars=4, above=0.24, tilt=20, drop=0.1, drift=0.1, settle=0.8, p=2.4, lens=24`.

```text
U = _BeatClock(grid, steps, drift=0.1, settle=0.8, p=2.4);  per_beat = 360/(4*turn_bars)   (22.5 deg a beat)
V: kicks +1 on each downbeat and -1 on beat 3 (0.8 beat, p 2.4);  y = clamp(V - V(T0), 0, 1)
target = (0, 0, 0.35H);  Hc = H + (above - drop*y)*d0;  r = (Hc - 0.35H)*tan(tilt)
pos = polar(-90 + per_beat*U(t), r, Hc);  roll 0;  lens    # picture turns a step each beat; drops closer on 1, lifts on 3
```

Hits: `whip` per step. Uses `camera=FISHEYE`.

### 5.20 The fisheye camera

`FISHEYE = dict(type='FISHEYE', lens=14.6, fov=180.0)`. In Blender this is a panoramic camera, Fisheye Equisolid, 14.6 mm
on the 36 mm sensor, 180° (Section 13.6). It is Cycles only.

The `lens` value in the plan (24 mm) is what EEVEE or a perspective fallback would show. A Chimera3D renderer without
panoramic projection can render the MF presets as a perspective camera at 14-16 mm. That changes the look, but not the
motion.

### 5.21 Computed activity at 85 / 128 / 174 bpm (4 bars, Mixxer subject (4.4, 1.7, 2.8))

| Code | 85 bpm | 128 bpm | 174 bpm |
|---|---|---|---|
| M240-3 | 15 cuts, steps 1 | 15 cuts | 15 cuts |
| M240-9 | 14 cuts | 14 cuts | 6 cuts (steps 2) |
| M60-3 | 7 cuts (steps 2) | 7 cuts | 3 cuts (steps 4) |
| M60-2 | 3 cuts (steps 4) | 3 | 3 |
| MB7 | 4 cuts + 12 kicks | same | same |
| MB8 / MB8h | 15 / 15 cuts | 15 / 15 | 15 / 7 |
| M240-4 | 16 whips, 8 laps per 8-bar loop | 5 laps | 4 laps |
| MB2 / MB3 | 16 snaps, 3 laps / 16 whips, 4 laps | 2 / 3 laps | 2 / 2 laps |
| C15-10 | whip + 15 snaps, 4 turns, rock 'wave' | 3 turns | 2 turns, `quick`, rock 'hop' |
| MB15 | 8 whips + 4 winds, roll 0..24° | same | same |
| MB16b | 16 whips + 16 roll steps, roll 0..720° | 3 laps | 2 laps |
| MB17 | 16 whips, 5 laps, roll 0..20° | 3 laps | 2 laps |
| MB18 | 4 whips, 3 laps | 2 laps | 2 laps |
| MB19 | 4 laps (1 bar each) | 2 laps (2 bars each) | 2 laps |
| MB20 | 16 whips, amp 75° | amp 61.8° | amp 45.3° |

---

## 6. (b) Eduard cameras (`bpmcams/eduard.py`)

### 6.1 Cut plan: section-level cut rules (lines 50-166)

```python
KINDS = ('intro', 'verse', 'build', 'drop', 'brk', 'outro')
SHOT_BEATS = dict(intro=[8], verse=[8, 6], brk=[8], outro=[8], drop=[6, 8, 4, 6, 8, 4])
BUILD_TAIL = [4, 2, 1, 1]
POOLS = {'intro': [('rise_reveal', 2), ('worm_push', 3), ('orbit_sway', 2)],
         'verse': [('orbit_sway', 3), ('worm_push', 2), ('fly_past', 1), ('detail_drift', 1)],
         'build': [('worm_push', 3), ('spiral_in', 3), ('rush_in', 1), ('underbelly', 1)],
         'drop': [('ground_skim', 3), ('orbit_whip', 3), ('rush_in', 3), ('underbelly', 2), ('worm_push', 2),
                  ('fly_past', 2), ('pull_out', 1), ('dutch_hold', 1)],
         'brk': [('orbit_sway', 2), ('detail_drift', 2), ('rise_reveal', 1)],
         'outro': [('pull_away', 1)]}
ENERGY = dict(intro=0.7, verse=1.0, build=1.0, drop=1.6, brk=0.6, outro=0.6)
BUILD_RISE = 1.2                      # a build's energy climbs from 1 to 2.2 at the drop
PUNCH_RATE, PUNCH_TAU = 4.0, 0.35     # the drop lunge: 4 x a second (x drop energy), gone with 0.35 s
CATCH_TAU = 0.35                      # the aim settling on the subject after a cut
SHAKE_IDLE, SHAKE_HIT = 0.0026, 0.0175  # his camera shake (radians): 0.15 degrees, about 1 more on kicks
```

- **Section kind** (`kind_of`, 81-89): `Drop→drop`, `Build→build`, `Intro→intro`, `Outro→outro`, `Break` and
  `Bridge→brk`. Otherwise go by pace: pace 2 → drop, 1 → verse, 0 → brk.
- **Punch**: the first stretch of a drop starts with Drop Punch if the label is Drop or the previous section was a
  build (`sectioncams.ed_sections`, 2382-2408).
- **Energy** (`section_energy`, 92-95): `ENERGY[kind] + (1.2*clamp(pos_in) if build)`. The move uses
  `e = camera Energy × that`.
- **Shot lengths in beats**:
  - builds use `build_beats(n)`: 8s, then a tail of 4, 2, 1, 1 when `n >= 8`; 2, 1, 1 when `n >= 4`; else `[n]`;
  - other kinds use `fill(SHOT_BEATS[kind], n)`: take the pattern in turn; trim the last shot by any overshoot; a last
    piece under 2 beats joins the one before. This fixes the kit's off-by-one bug.
- `cut_plan(sections, seed=7, last=None)` (125-166), with `rng = random.Random(seed)`:
  - every cut is on a whole beat (`c0 = ceil(k0)`, `c1 = floor(k1)`); a pickup sliver under half a beat joins the
    first shot;
  - the move is drawn by weight from the kind's pool, excluding the previous move ("never the same move twice in a
    row");
  - `dir` alternates +1/-1 (Mixxer applies it as Mirror);
  - output: `[dict(k0, k1, kind, code, sec, dir)]`.
- Mixxer's seed is `crc32(song name) & 0xFFFF` (`sectioncams._song_seed`). The measured result is 0.36-0.38 cuts a
  second at 140 bpm.

### 6.2 The moves (`plan`, lines 194-342)

Setup:
- `R` = half the footprint diagonal, `0.5*sqrt(L² + W²)`. `H` = height. `T = frames/fps`.
- `kind`, `pos_in`, `span` (the section's seconds) and `bar` (a bar's seconds) come from `ctx`.
- `e = energy*section_energy(kind, pos_in)`. `d = +1` (or -1 if `ctx.dir < 0`).
- `rnd = random.Random(seed)` (Mixxer's seed is the camera block uid). Four draws in this order:
  1. `th0 = radians(rnd.uniform(-70, 70) + (180 if rnd.random() < 0.25 else 0))`;
  2. `dutch = d*rnd.uniform(4, 12)*min(1.4, e)`;
  3. `ph = 0 if rnd.uniform(0, 2π) < π else π`;
  4. `rd = (0.35 + 0.35*rnd.random())*sqrt(e)*(1 if rnd.random() < 0.7 else -1.1)` (log-distance breathing rate:
     pushing 70 % of the time).
- `psway = 2*bar`, `dmin = 1.15R`, `dmax = 3.6R`.

Helpers:
- `sway(amp, t) = 0.9*amp*sin(2πt/psway + ph)` (degrees; the tilt sways over two bars).
- `ring(θ, dist, h) = (dist cos θ, dist sin θ, h)` and `side(θ) = (-sin θ, cos θ, 0)`.
- `breathe(base, t, k=1, lim=1.15)`:
  `Ltot = lim*tanh(k*rd*T/lim)`; `d0 = max(base, 1.15R*exp(Ltot))` if `rd > 0` else `base`;
  `L = lim*tanh(k*rd*t/lim)`; return `max(1.1R, d0*exp(-L))`.
- `catch(θ, t, amt) = (side(θ), amt*R*d*exp(-max(t, 0)/0.35))`. The aim starts off to the side and settles on the
  subject in 0.35 s. Add `side*k` to the aim.
- `push(r0, r1, t, punch)`: `Lg = r0 t + 0.5(r1 - r0)t²/T`; with a punch, add `A*0.35*(1 - e^{-t/0.35})`, where
  `A = 4*min(1.4, e/1.6)`. Before t = 0 the punch term is `A*t`.
- `fit_push(r0, r1, punch)`: `Lp = A*0.35` if punch; `Lb = 0.5(r0 + r1)T`; if `Lb + Lp > ln(dmax/dmin)`, scale r0 and
  r1 by `max(0, room - Lp)/Lb`; `L = 0.5(r0 + r1)T + Lp`; return `(r0, r1, max(1.6R, dmin*exp(L)))`.

Each move returns `(pos, aim, roll_deg, lens)`, with `θ` in radians, `t` in seconds and angles converted with
`rad()` where noted:

| Move | Position | Aim | Roll | Lens |
|---|---|---|---|---|
| worm_push / drop_punch | `ring(th0 + rad(4dt), max(d0w*exp(-push(r0,r1,t,pn)), 1.08R), (0.06 + 0.05*min(1, t/T))H)`; build: `r0 = 0.3 + 0.5pos_in`, `r1 = 0.45 + 0.45*min(1, pos_in + T/span)`; else `r0 = r1 = 0.38e`; `(r0, r1, d0w) = fit_push(r0, r1, pn)` | (0,0,0.62H) | `0.6*dutch + sway(14√e, t)` | 15 |
| rush_in | `rr = 0.75√e`; `d0r = min(4R, dmin*exp(rr T))`; `rr = ln(d0r/dmin)/T`; `ring(th0 + rad(3dt), max(d0r*exp(-rr t), 1.08R), 0.3H)` | (0,0,0.5H) + catch(th0, t, 0.5) | `0.8*dutch + sway(12√e, t)` | 16 |
| pull_out | `ring(th0 - rad(5dt), min(4.5R, 1.2R*exp(0.6√e t)), 0.25H)` | (0,0,0.5H) | `dutch + sway(14√e, t)` | 16 |
| orbit_sway | `ring(th0 + d*rad(18e)*t, breathe(2.2R, t), 0.35H)` | (0,0,0.5H) | `dutch + sway(24√e, t)` | 18 |
| orbit_whip | `θ = th0 + d(w1 t + (w0 - w1)*0.3*(1 - e^{-t/0.3}))`, `w0 = rad(150)`, `w1 = rad(22e)` (t ≤ 0: `th0 + d*w0*t`); `ring(θ, breathe(2.0R, t), 0.25H)` | (0,0,0.5H) + catch(θ, t, 0.5) | `1.2*dutch + sway(24√e, t)` | 16 |
| ground_skim | `ring(th0, breathe(1.55R, t, 0.5), max(0.03H, 0.03)) + side(th0)*x`, `x = -0.8Rd + 1.6Rd(t/T)` | (0,0,0.45H) + catch(th0, t, 0.35) | `sway(17√e, t)` | 14 |
| underbelly | `ring(th0 + rad(8dt), 1.05R, max(0.03H, 0.03))` | (0,0,1.0H) | `dutch + d*30e*t` (spins) | 14 |
| fly_past | `ring(th0, 1.3R, 0.5H) + side(th0)*x`, `x = -1.8Rd + 3.6Rd(t/T)` | (0,0,0.5H) + catch(th0, t, 0.35) | `0.5*dutch + sway(14, t)` | 16 |
| spiral_in | `(r0s, r1s, d0s) = fit_push(0.2 + 0.4pos_in, 0.5 + 0.4pos_in)`; `ring(th0 + d*rad(30e)*t, max(d0s*exp(-push(r0s, r1s, t)), 1.08R), (0.15 + 0.4*clamp(t/T))H)` | (0,0,0.55H) | `dutch + 20dt + sway(17, t)` | 16 |
| rise_reveal | `u = smoothstep(clamp(t/T))`; `ring(th0 + rad(6dt), (2.3 - 0.3u)R, (0.05 + 0.65u)H)` | (0,0,(0.3 + 0.3u)H) | `0.5*dutch + sway(8, t)` | 18 |
| detail_drift | `ring(th0 + rad(5dt), breathe(1.3R, t, 0.5), 0.5H)` | (0,0,0.6H) + side(th0)*0.25Rd | `0.5*dutch + sway(6, t)` | 28 |
| dutch_hold | `ring(th0, breathe(1.7R, t), 0.2H)` | (0,0,0.55H) | `18d + sway(5, t)` | 16 |
| pull_away | `u = clamp(t/T)`; `ring(th0 + rad(8dt), 1.8R*exp(0.35t), (0.3 + 0.6u)H)` | (0,0,0.5H) | `0.4*dutch` | 18 |

`state(f)`: `pos, aim, roll, lens = pose((f-1)/fps)`; return `pos, aim - pos, -roll, lens`. The roll is negated because
Eduard's roll turns the picture the other way round from the BPM cameras' convention. An Eduard plan has no cuts and no
hits; `n = frames`.

### 6.3 Eduard's camera shake (lines 346-375; applied in `sectioncams.ed_shake_curve` and `_ed_shake`, 2441-2478)

```python
def shake_value(kick, drop, bass, hot):
    return max(0.0, min(1.2, 0.55 * kick + 0.9 * drop + 0.2 * bass * (1.0 if hot else 0.0)))
def shake_phases(seed):
    rnd = random.Random(int(seed) + 1)
    return [rnd.uniform(0, 6.28) for _ in range(6)]
def shake_angles(frame, s, ph, amount=1.0):
    a0, a1 = SHAKE_IDLE * amount, SHAKE_HIT * amount
    f = float(frame)
    x = (a0 + a1 * s) * (math.sin(f * 0.37 + ph[0]) + 0.6 * math.sin(f * 1.91 + ph[1]))
    y = (a0 + a1 * s) * (math.sin(f * 0.29 + ph[2]) + 0.6 * math.sin(f * 2.23 + ph[3]))
    z = (0.6 * a0 + 0.5 * a1 * s) * math.sin(f * 0.53 + ph[4])
    return x, y, z
```

- `kick`: Mixxer's per-frame kick channel, the hit envelope (0..1).
- `bass`: the bass level.
- `hot`: true inside drop sections.
- `drop = exp(-(t - t_drop)/(0.5*bar))` after the start of each punched drop.

`frame` is the **scene frame number** at 24 fps, so the frequencies are per frame: 0.37 → 1.41 Hz, 1.91 → 7.30 Hz,
0.29 → 1.11 Hz, 2.23 → 8.52 Hz, 0.53 → 2.02 Hz. The amplitude is 0.0026 rad (0.15°) idle plus 0.0175 rad (1.0°) per
unit of `s`, so the peak is about (1 + 0.6) times that. Angles are an XYZ Euler on the camera's own axes:
`q_row = q_camera ⊗ shake_quat(x, y, z)`. The quaternion multiply is `qmul` (Hamilton, w-x-y-z), using the
key's own scene frame.

Telemetry targets measured on his reels (`HIS`, line 443):
- `push_median` 0.09-0.43 /s, `push_p90` 0.54-1.16;
- `moving_frac` 0.59-0.91;
- `roll_median` 10-20 °/s, `roll_p90` 30-50;
- `drift_median` 0.05-0.12 and `drift_p90` 0.21-0.52 frame short-sides per second;
- `punch_peak` 1.3-2.4;
- `cuts_per_s` 0.28-0.5;
- `shot_s` 2.4-3.5 s.

---

## 7. (b) Machine Shot kit math worth porting

### 7.1 Data-driven C-shots (`shots/msk_kit/cutcore.py`, `cuts_spec*.py`; pure Python)

Every C shot starts and ends on O2b-4's whip. The whip is in frames:
`handle_az(f, n) = -90 + WM(f-1) + AW((1 - e^{-(f-1)/TAUF}) + (e^{-(n-f)/TAUF} - e^{-(n-1)/TAUF}))`, with
`WM = 0.708 °/frame`, `AW = 58.5°` and `TAUF = 4.35 frames`.

The middle is described in "middle time" `m`, which runs 0→1 from frame `1+edge` to frame `n-edge` (`edge = 13`
frames). It uses tracks of keys interpolated with flat-ended pchip (`cutcore.track`):
- `az`: extra degrees;
- `azabs`: absolute degrees;
- `d`: × the standard distance;
- `h`: metres;
- `t`: aim point, a point of interest, or `(poi, offset)`;
- `p`: orbit-centre offset;
- `lens`: mm;
- `roll`: degrees;
- `*_end` values for the whip out;
- steady middles: `wmid` (°/frame), `loop` k (seamless), or `steady` with `turns`.

State: `az = handle_az + G(m)`; `pos = (px + d0*D(m) cos az, py + d0*D(m) sin az, H(m))`; `look = T(m) - pos`; `roll = R(m)`;
`lens = L(m)` (`make_state`, 108-161).

Examples from `cuts_spec.py` (n = 90 frames; verbatim):

```python
dict(id='C3', title='Whip, Lens Punch', ..., lens=[(0.06, 40.0), (0.55, 31.0)])            # 24 -> 40 mm in 4 frames as the whip lands, back to 24 by f77
dict(id='C5', title='Whip, Dolly Zoom Out', ..., lens=[(0.7, 50.0)], d=[(0.7, 2.08)])      # 24 -> 50 mm while the distance doubles
dict(id='C8', title='Whip, Crash Zoom', ..., lens=[(0.30, 24.0), (0.36, 70.0), (0.62, 70.0), (0.68, 24.0)],
     t=[(0.30, (0.0, 0.0, 1.0)), (0.36, 'console'), (0.62, 'console'), (0.68, (0.0, 0.0, 1.0))])
dict(id='C10', title='Whip, Top Down', ..., h=[(0.5, 5.2)], d=[(0.5, 0.55)], t=[(0.5, (0.1, 0.0, 0.2))], lens=[(0.5, 22.0)])
dict(id='C12', title='Whip, Spiral Lap', ..., turns=1, h=[(0.5, 2.4)], d=[(0.5, 0.75)], t=[(0.5, (0.0, 0.0, 0.4))])
dict(id='C13', title='Whip, Barrel Roll', ..., roll=[(0.2, 0.0), (0.8, 360.0)], roll_end=360.0)
```

Whip-cut set-ups inside one shot (`make_setups_state`, 168-204): the first set-up starts at -90, the last ends at +90,
and middle set-ups have their own `az0`.

### 7.2 Beat accents, lens punch and push (`shots/msk_kit/beatcore.py`; pure Python)

```python
def pulse(f, at, decay, attack=1.0):      # 0 before, smoothstep up over `attack` frames to 1 on frame `at`, then exp decay
    if f < at - attack: return 0.0
    if f < at:
        u = (f - (at - attack)) / attack
        return u * u * (3 - 2 * u)
    return math.exp(-(f - at) / decay)
# accents [(beat number, kind, amount, decay frames)]:
#   'punch': lens = lens * (1 + amount * pulse)      e.g. +16 % on beats 2-4, decay 3 frames (M120-1 in round 13)
#   'push' : d    = d    * (1 - amount * pulse)      e.g. 14 %, decay 5 frames
```

Steady-tempo closed forms (frames at 24 fps, beat = 1440/bpm frames):
- `beat_orbit_az(f, n, period, laps, a=0.7) = -90 + 360·laps·p + (360·laps/q)·a·sin(2πqp)/(2π)`, with
  `q = n/period` and `p = (f-1)/n`.
- `snap_orbit_az(f, n, period, laps, snap, width=1.3) = -90 + w(f-1) + snap(S(f) - S(1))`, with
  `w = (360·laps - q·snap)/n` and `S(g) = Σ_k sig((g - 1 - k·period)/width)`.

**Use with care**: in round 13/14 the user removed the punches and pushes from the music shots (Section 0, point 6). If
Chimera3D offers zoom punches, make them opt-in, for example a separate "edit FX" layer.

Other "punch" sources in Mixxer:
- Eduard's Drop Punch, a dolly rush (6.2).
- The orbit rig's kick dolly: `punch = 0.06` of the radius per kick (Section 9).
- The Machine Shots C3, C17-4, C38, C39, P5, A50-4 and A50-6, which have lens punches baked in.

### 7.3 Easing presets (`shots/msk_kit/presets.py:31-123`) and key semantics (`shotlab.K`, 770-783)

`K(frame, value, vel/vin/vout = slope in value units per frame, inn/out = handle length as a fraction of the previous/next segment (default 1/3), interp, easing, ht)`.
The slope defaults to 0 at the ends and to the neighbours' average inside. `anim()` builds Blender Bezier keys with
FREE (or ALIGNED) handles at `(f ∓ a·dt, v ∓ slope·a·dt)` (818-887).
- The peak speed of a flat-to-flat segment is `average/(1 - handle fraction)`.
- `avg = (v1 - v0)/(f1 - f0)`; slopes below are multiples of it.

| Preset | Keys |
|---|---|
| linear | 2 keys, LINEAR |
| hard_s s | 2 keys, flat ends, handles `HARD_S = {1: 0.70, 2: 0.85, 3: 0.90}` (peak 3.3 / 6.7 / 10 × average) |
| expo_s | 2 keys, interp EXPO, easing EASE_IN_OUT |
| inverse_s s | 3 keys: `K(f0, v0, vout=e·avg, out=ho)`, `K(mid, mid value, vel=m·avg, inn=hm, out=hm)`, `K(f1, v1, vin=e·avg, inn=ho)`; `INVERSE_S = {1: (2.0, 0.22, 0.22, 0.46), 2: (2.6, 0.15, 0.34, 0.34), 3: (4.4, 0.08, 0.19, 0.61)}` (end slope, middle slope, end handle, middle handle) |
| landing s | `_two(out, in, s0=0, s1=e)`; `LANDING = {1: (0.15, 0.60, 0.20), 2: (0.15, 0.85, 0.08), 3: (0.15, 0.95, 0.03)}` (out, in, end slope) |
| glide s | `GLIDE = {1: (1.3, 0.30, 0.45, 0.35), 2: (1.6, 0.30, 0.55, 0.18), 3: (1.9, 0.30, 0.65, 0.08)}` (start slope, out, in, end slope) |
| launch s | `LAUNCH = {1: (0.50, 0.30, 1.4), 2: (0.65, 0.30, 1.8), 3: (0.75, 0.25, 2.4)}` (out, in, end slope) |
| overshoot s | `K(f0, v0, out=0.3)`, `K(f0 + 0.6d, v1 + a·span, vel=0, inn=0.4, out=0.45)`, `K(f1, v1, inn=0.6)`; `OVERSHOOT = {1: 0.04, 2: 0.10, 3: 0.15}` |
| bounce s | first peak at `f0 + 0.42d`, half-cycle `0.115d`; `BOUNCE = {1: (0.11, [-0.045]), 2: (0.12, [-0.05, 0.021]), 3: (0.13, [-0.055, 0.023, -0.01])}` |
| hitch | 3 keys AUTO_CLAMPED, smoothing NONE |
| hold | 3 keys, middle key flat (`vel=0`, handles 0.5) |
| step | 4 keys, CONSTANT |
| ratio | not a timing: `LOG(a, b) = a*(b/a)^p` (distance or focal length change by an equal ratio per unit of progress `p`) |
| shake s | handheld noise level `SHAKE = {1: 1.0, 2: 2.0, 3: 3.5}` (Section 10) |

A pure-Python port of these presets needs a Blender-compatible cubic-Bezier F-curve evaluator: solve for the curve
parameter from x, then evaluate y. Blender's keyframe Bezier is a standard cubic between the key and its two handles.

### 7.4 Notable high-motion Machine Shots as formulas (`shots/msk_kit/shots_r9.py`)

A40 "Vortex" (670-681). The whole move rides one progress curve
`p = Bezier K(1, 0, vout=0.3·avg, out=0.45) → K(90, 1, vin=0.15·avg, inn=0.5)`:
- orbit azimuth `-40 → 410°` (LERP);
- distance `15 → 3.9 m` (LOG ratio);
- height `7 → 0.9 m` (LOG);
- roll `-30·sin(πp)`;
- 28 mm, target (0.1, 0, 0.6).

A24-6 "Slingshot Orbit, Harder" (417-427) uses 4-key curves:
- azimuth: `K(1,300,vout=0.2,out=0.35), K(18,312,vel=0,inn=0.5,out=0.42), K(44,36,vel=-1.3,inn=0.42,out=0.12), K(90,30,vin=-0.05,inn=0.6)`;
- distance (m): `K(1,9.5,...), K(18,11.5,vel=0,...), K(44,6.05,...), K(90,5.9,...)`;
- height (m): `1.6, 2.6 (f18), 1.0 (f44), 0.95 (f90)`;
- bank: `0 (f18) → 28° (f32) → 0 (f52)`;
- 28 mm. The whip runs 276° in 26 frames, peaking at about 430 °/s.

### 7.5 Retiming any canned move to the song's bars (`shots/retime.py`; numpy)

- Recorded rows have 13 fields: `x, y, z, qw, qx, qy, qz, lens, ortho, shift_x, shift_y, focus, fstop`. There are
  `steps = 8` rows per frame, from frame 1 to n + 1, in the box frame.
- `Shot.pose(s, setup)` interpolates within a set-up (linear position, nlerp quaternion). Before a set-up starts it
  extrapolates backwards from the set-up's first samples; past its end it holds the last sample.
- **Bars per lap** (`auto_bars`, 172-188):
  - `want = native_seconds/(bar_s·speed)`; take the N in (0.5, 1, 2, 4, 8, 16, 32) nearest in log.
  - Music shots on the beat use `N = beats/4 · 2^m`, constrained to whole song beats per lap.
  - Example: a 90-frame shot is 2 bars at 128 bpm. A 192-frame 120-bpm shot stays at 4 bars from about 85 to 170 bpm.
- **Felt speed**: `felt_speed(factor, intensity, depth=1) = factor·2^((intensity - 0.5)·depth)`, from 0.71× to 1.41×.
- **Shot time** (`Section.u`): laps since the start, linear in the song's bars (or in beats with `beat_lock`).
  `s = 1 + (u - lap)·n`. Loops wrap seamlessly; other shots restart every N bars on the downbeat.
- **Keys** (`section_keys`, 232-275): every half frame, plus a quarter frame after each cut. The same rule as
  `key_times`, Section 13.2.
- `to_world(rows, base, heading, scale, mirror, distance, aim_z, floor)` (286-313): Section 13.4.

---

## 8. (b) Drum Cam: onset-driven cut rules (`shots/drumcam.py`)

- **Grid points**: every R bars (Change Every), counted from each section's first bar line. A section always starts on
  a new shot, unless Change Every is SONG there.
- **When a bar k is due**:
  - normally `k - last_cut_bar >= R` and `(k - section_start) % R == 0`;
  - for BUSY, `R = max(1, R/busy(k))` and only the first condition applies.
- **Finding a drum moment** (`moment`, 198-209):
  - KICK, BUSY: the best kick within `w = min(0.25, R/4)` bars of bar line k. Its score is
    `strength·(1 - 0.6·clamp(|t - t_k|/half_window))`; the threshold is 0.12. The cut snaps to the bar line if the
    kick is within `TOL = 0.045` s of it.
  - SNARE: the best snare within `min(0.5, R/4)` bars, snapped to its nearest beat if within 0.045 s; threshold 0.12.
  - FILLS: look at bar lines j within `w = clamp(R/2, 0.5, 4)` bars. Candidates:
    - crash: a cymbal hit within ±0.045 s, scoring `0.6 + 0.4·strength`. Without a cymbals channel, a hats hit of
      strength ≥ 0.85 scores `0.55·strength`;
    - fill: at least 2 toms, or at least 3 toms + snares, in the beat before the bar line; scores 0.85;
    - entry: drums level over the bar after > 0.35 and the bar before < 0.35 × that; scores 0.95.

    The score is reduced by `0.02·|j - k|`; the threshold is 0.5.
- **Validity**: a cut is accepted only if it is at least 0.5 bar after the previous cut and at least 0.5 bar before the
  region's end. A grid point with no moment keeps the shot going, so a breakdown stays on one shot.
- **BUSY scale** (`_busy_scale`, 212-221): the drum hit rate over the 2 bars before (kick + snare + 0.5 × hats + toms
  per second) against the song's own 40th and 75th percentiles gives 1×, 2× or 4× more cuts.
- **Shot choice** (`choose`, 288-309): take the drums level over the clip (`< 0.35` low, `< 0.7` mid, else high). Pick
  that tier of the preset's pool in turn, never the same shot twice in a row; every other clip is mirrored.
- **Lap length** (`lap_bars`, 312-320): the N nearest the shot's native speed. With "Whole Move per Cut", use the
  clip's length if `0.4 <= speed <= 2.5`.

---

## 9. (b) Mixxer's orbit rig and the orbit presets

### 9.1 The rig (`viz/scene.py:271-381`)

Objects:
- `MX_CamCtrl`: an empty holding the knobs as custom properties.
- `MX_CamTarget`: an empty.
- `MX_CamPivot`: an empty that rotates about Z.
- `CAM_Mixxer`: the camera, parented to the pivot, with a TRACK_TO constraint on the target (track -Z, up Y). Its data
  has `clip_start 0.05`, `clip_end 600` and `sensor_width 36`.

Audio channels live on `AUDIO_CTRL`: `beat`, `kick`, `kick_gain`, `snare`, `drop`, `bar`, `kick_acc` and `mx_bpb`.

`CAM_KNOBS` (key, default, min, max):

| Knob | Default | Range | Meaning |
|---|---|---|---|
| mode | 0 | 0-4 | 0 orbit (beat-synced), 1 static front, 2 slow drift, 3 tunnel, 4 orbit following the song |
| bars_per_orbit | 16 | 1-128 | bars for one full turn |
| orbit_dir | 1 | -1..1 | 1 counter-clockwise |
| orbit_offset | 0 | -180..180 | start angle (deg) |
| orbit_range | 40 | 0-360 | swing in degrees (360 = full circle) |
| orbit_kick | 0 | 0-45 | full-circle orbit: degrees every kick pushes it on round |
| radius | 11 | 1-80 | distance from the centre (m) |
| height | 1.2 | -10..30 | camera height |
| target_z | 0.4 | -10..20 | aim height |
| lens | 32 | 8-200 | focal length (mm) |
| punch | 0.06 | 0-0.6 | dolly-in on the kick (share of the radius) |
| shake | 0.03 | 0-0.5 | camera shake on the snare (m) |
| drift | 0.35 | 0-3 | slow sway (m) |
| drop_zoom | 0.12 | -0.5..0.5 | extra dolly-in while the drop plays |

Driver expressions (verbatim, `viz/scene.py:332-336, 379-381`). The short variable names are: `m` mode,
`n` bars_per_orbit, `d` dir, `o` offset, `r` range, `R` radius, `h` height, `t` target_z, `p` punch, `s` shake,
`dr` drift, `z` drop_zoom, `b` beat, `k` kick, `kg` kick_gain, `sn` snare, `dp` drop, `B` bar, `ka` kick_acc,
`kk` orbit_kick, `ph` orbit_phase.

```text
cam.location.x = (m==3)*(s*sn*sin(b*17))+(m!=3)*(dr*sin(b/16*6.283185)+s*sn*sin(b*23))
cam.location.y = (m==3)*(-R*0.15)+(m!=3)*(-R*(1-p*clamp(k*kg,0,1.2)-z*dp))
cam.location.z = (m==3)*(t+s*sn*sin(b*13))+(m!=3)*(h+0.25*dr*sin(b/24*6.283185)+s*sn*sin(b*19))
target.location.y = (m==3)*R*2 ;  target.location.z = t ;  cam.data.lens = lens
pivot.rotation_euler.z = (m==0)*(o*0.017453+d*(r*0.017453*sin(T*6.283185)*(r<359)+(T*6.283185+ka*kk*0.017453)*(r>=359)))
                       + (m==2)*(o*0.017453+0.12*sin(b/32*3.141593)) + (m==4)*(o*0.017453+d*ph*6.283185)
                       with T = B/n  (bars / bars per orbit; songs baked before tempo maps: b/(q*n))
```

Reading these:
- **Kick punch**: the camera dollies in by `punch × radius × kick envelope`, plus `drop_zoom × radius` while `drop` is on.
- **Snare shake**: sinusoids in the beat count at 23, 19 and 17 rad/beat, about 7.8 Hz at 128 bpm, with amplitude
  `shake × snare` metres.
- **Drift**: sideways `drift·sin(2π·beat/16)` and vertical `0.25·drift·sin(2π·beat/24)`.
- **Mode 0 with `orbit_range` < 359**: a sinusoidal swing of ± range degrees with a period of `bars_per_orbit` bars.
- **Mode 0 with a full circle**: one turn every N bars, plus `orbit_kick` degrees per kick.

### 9.2 Orbit presets (`orbits.py`)

- **L4, L8, L16, L32**: `orbit_range = 360`, `bars_per_orbit = N`, mode 0.
- **AUTO**: mode 4. The rig reads `orbit_phase` (revolutions), baked per frame by `speed_plan` (67-156). The plan is in
  bars (`bpb = 1`):
  - speeds in revolutions per bar: calm `1/calm_bars` (16 by default) for Intro, Break and Outro; main `1/main_bars`
    (8) for everything else; drop `1/drop_bars` (4) for Drop or `drop_start`;
  - a Build ramps with smoothstep from the main speed to the drop speed when the next section is a Drop; otherwise it stays at the main speed;
  - every change between sections is a smoothstep ramp centred on the section line, `ramp_beats/bpb` wide (8 beats by
    default) but at most half of either section;
  - `phi` is the cumulative trapezoid integral;
  - every section start is pulled onto a quarter turn by adding a cosine bump of speed `(1 - cos 2πu)/L·Δ` spread over
    the previous section (never slowing below 60 %, never backing up). With `front_on_drop`, a drop is pulled onto a
    whole turn (head-on) if that needs at most `max(0.75, 1.5·R)` more turn. Sections shorter than 2 bars are not
    aligned.
- **Feel-based speeds** (`feel_bars`, 174-178): `bars = 2^interp(intensity, (0.2, 0.5, 0.85), log2(calm, main, drop))`,
  and the speed is `feel_factor/bars`.

---

## 10. (b) Kinetic simple camera moves and handheld noise

`camera_move(M, kind, f0=1, f1=90, lens=35, preset=None, strength=2, fill=0.78, az=35, span=None, height=None, shake=0.0)`
(`kinetic/motion.py:176-240`). The rig is an orbit rig round the machine box: target at `0.45·H`, camera height
`h = height or max(0.62·H, 1.1)`, and the distance fitted so the box fills `fill` of the frame.

| kind | Motion | Default timing |
|---|---|---|
| turntable | full 360° loop from `az` | linear (cyclic) |
| orbit | `az → az + span` (60°) | linear |
| push_in | distance `d0 → 0.62·d0` in ratio space (`d0·(d1/d0)^p`), driven by a progress curve; azimuth +8° | landing 2 |
| pull_out | `0.68·d0 → 1.1·d0` | landing |
| crane_up | z `0.4 → max(2.4·H, 3)`; azimuth +15° linear | hard_s |
| crane_down | the reverse | glide |
| truck | azimuth 90; camera y `-0.45L → 0.45L`; target x `-0.3L → 0.3L` | hard_s |
| fly_by | azimuth 90, 24 mm, camera at `d = max(1.6·W + 1, 0.6·dist)`, z `0.9h`, y `1.2L → -1.2L`, tracking the machine | linear |
| dolly_zoom | lens `24 → 70` mm, distance driven as `lens·(dist/24)` (the subject holds its size) | hard_s |
| reveal_low | z `0.15 → h` and azimuth `az - 25 → az` | landing |

Handheld noise (`_handheld`, 243-249) uses Blender NOISE modifiers on `rotation_euler`, blend ADD, depth 1, given as
(scale in frames, strength in degrees) × level:
- X: (72, 0.9), (23, 0.32)
- Y: (95, 1.2), (29, 0.4)
- Z: (83, 0.5), (31, 0.16)

Phases are `1.3 + idx·3.07 + k·1.91` and offsets `idx·5 + k·2`.

The lab's `shotlab.add_shake` (`SHAKE_LAYERS`, 637-641) uses REPLACE blend, roughness 0.55 and depth 2 on the first
layer, with strength × level (1, 2 or 3.5):
- tilt: (72, 0.9), (23, 0.32), (6.5, 0.07)
- pan: (95, 1.2), (29, 0.4), (7.5, 0.08)
- roll: (83, 0.55), (31, 0.18)

"Replace noise gives about ±0.15-0.3 × strength."

Object rumble (`motion.shake`, 123-152): location noise, ADD, scale 6 frames, strength `2 × 0.02` m; rotation noise,
scale 7.8 frames, strength `2 × 0.6°`.

Blender's NOISE modifier cannot be reproduced exactly outside Blender. For an engine-agnostic port, use a sum of
sinusoids, as Eduard's shake does, or a seeded value noise.

---

## 11. (b) Arrangement-level cut rules: Auto Shots (`sectioncams.auto_fill`, 4099-4254)

1. **Stretches** (`auto_parts`, 4055-4068): start from the song's sections.
   - Cut them where the tempo really changes: tempo-map parts of at least 4 bars and at least 8 % apart, at least 2
     bars into a section (`shots.tempo_changes`, ratio 1.08).
   - Cut them every `auto_every` bars (8 by default; 4, 16, or 0 = one per section), counted from the first whole bar
     line.
   - A last piece under 4 bars joins the one before (`split_parts`).
   - Your own cameras stay on, and no Auto Shot starts inside one (`around_yours`).
2. **Pace per stretch** (`shots.pace_class`, 223-240):
   - with the mean `intensity` measured: below 0.36 calm (0), from 0.66 fast (2), else medium (1); a Drop is never calm;
   - without it, by label: Intro, Break, Outro and Bridge calm; Drop and Build fast; the rest medium;
   - a feel factor below 0.75 (felt half time) is one step calmer; above 1.5 (double time), one step faster.
3. **BPM-camera pool** (`bpmcams.auto_pool`, 442-462):

   ```python
   AUTO_PACE = {0: ['MB9', 'MB10', 'MB21', 'M60-2', 'M60-3'],
                1: ['C15-10', 'MB2', 'MB3', 'MB6', 'MB8', 'M240-4'],
                2: ['M240-3', 'M240-9', 'MB8', 'MB15', 'MB16b', 'MB17', 'MB18', 'MB19', 'MB20', 'MB7']}
   AUTO_FISHEYE = {0: ['MF13'], 1: ['MF1', 'MF4', 'MF5', 'MF9'],
                   2: ['MF2', 'MF3', 'MF6', 'MF7b', 'MF8', 'MF10', 'MF11', 'MF12', 'MF14']}
   AUTO_LABEL = {'Build': ['MB17', 'MB19'], 'Drop': ['MB15', 'MB16b', 'M240-3']}
   ```

   - The pool order is: favourites of the pace, then `AUTO_LABEL[label]`, then `AUTO_PACE[pace]`, then (Cycles only)
     `AUTO_FISHEYE[pace]`.
   - Remove anything turned down at the stretch's tempo band; deduplicate.
   - Take turns per (pace, label), avoiding the previous camera and the last two BPM cameras.
   - `mirror = (index % 2 == 1)`: neighbours turn opposite ways.
   - Felt in half time: MB8 becomes MB8h; other presets get Energy 0.7.
4. **Lights** (not camera): Drop gets DRUMS (kick-triggered); Build gets TUBES (beat); Main, Chorus or fast get FLASH (kick).
5. **Eduard mode** (`auto_fill_eduard`, 4267-4351): never every N bars. His cut plan runs over each stretch in song
   beats (6.1), with mirror = `dir < 0` and Energy 1.

---

## 12. (c) Data representations

### 12.1 `bpmcams/music_catalog.json`

Top level: `version` ("1.3"), `how` (summary text), `steps` ([1, 2, 4]),
`snap_deg` ([[0.25, 30], [0.5, 40], [1, 70], [2, 90]]), `shots` (35). Each shot has:

| Field | Type / values | Meaning |
|---|---|---|
| `code` | "M240-3", "MB15", "MF7b" ... | id (M = best-of music shot, C15-10 = the low-and-close loop, MB = new beat shots, MF = fisheye) |
| `name` | str | display name |
| `machine` | KX033, SCL1000, E400AJPN | what it was reviewed on (excavator, loader, lift) |
| `bpm`, `frames` | 240/60/120 and 192 for the six best-of; `null` otherwise | the original kept shot's tempo and length |
| `kind` | cuts, orbit, loop, ping-pong, still, swing, spin | |
| `what` | str | user-facing description |
| `group` | best, new | |
| `feel` | best, beat, calm, crazy, fisheye | library group |
| `recipe` | `{"pattern": ..., overrides..., "pace": 0.5}` | mirrors `beatloop.RECIPES` (looks omitted; `camera` included) |
| `at` | 3 strings `"85 bpm: ..."`, `"128 bpm: ..."`, `"174 bpm: ..."` | what it does in each tempo band, with example seconds |
| `loop_bars` | `{"85": 4.0, "128": 4.0, "174": 4.0}` | bars in one seamless loop at that tempo |
| `drop` | e.g. `["174"]` (optional) | tempo bands where it was turned down |

### 12.2 `beatloop.RECIPES` (code → pattern + settings)

Verbatim excerpt (`beatloop.py:1955-1984`):

```python
'M240-3': dict(pattern='beat_cuts', looks=M240_3_LOOKS, whips='scaled', cut_gap=0.3),
'M240-4': dict(pattern='whip_orbit', loop_bars=8),
'MB2': dict(pattern='snap_orbit', height=('steps', 0.35, 3.0), lens=20.0, d=0.95),
'MB7': dict(pattern='bar_cut', looks=MB7_LOOKS, out_whip=False, wmid=0.25 * 24, settle=0.7, p=2.5),
'MB8': dict(pattern='ping_pong', looks=MIX, plus=[OVER, HIGH34, TOP, DUTCH2], minus=[FLOOR, HERO, DUTCH],
            cyclic=True, cut_gap=0.3),
'MB15': dict(pattern='slingshot'),
'MB16b': dict(pattern='barrel_orbit', roll_steps=8, roll_every=2),
```

The full table is in Section 2.1 and the per-pattern overrides in Section 5.

A Chimera3D preset can use the same shape: `{code, name, what, pattern, params, pace, needs_fisheye, drop_bands, loop_bars}`.
`build(code, grid, subject, ..., **over)` lets any parameter be overridden per call.

### 12.3 `shots/library.json` (Machine Shots)

`{version: 1, count: 369, categories: [[key, label, desc] × 10], preview: {frames: 16, width: 224, height: 126}, shots: [...]}`.
Each shot has: `code`, `title`, `desc`, `cat`, `frames` (90, 96, 180, 192 or 270), `machine`, `kind` (K/S/J), and `tempo`
(60/120/240 for music shots, else null; the bpm can also be parsed from "NNN bpm" in `desc`).

The shot itself is not data: `catalog.py` maps each code to the bpy builder function in `shots_r*.py`. The C-shots and
M-shots of rounds 12-16 are data in `cuts_spec*.py`, run through `cutcore` or `beatcore`.

### 12.4 Recorded shot (`shots/sample_job.py`, FORMAT 2)

`{format, code, n, steps: 8, size: [L, W, H], radius, loop, cuts: [frames, timed to 1/1000], ortho, dof, sensor, rows: [[x, y, z, qw, qx, qy, qz, lens, ortho_scale, shift_x, shift_y, focus, fstop] × (n·steps + 1)], motion blur settings}`.
Coordinates are in the box frame (x forward, y left, z up from the floor). Cached per subject shape in
`<cache>/_shots/<kit version>/`, a few hundred kB each.

### 12.5 A camera block in a Mixxer scene (`sectioncams.MixxerShotBlock`, 233-280)

- `b0`, `b1`: bars.
- `shot`: Machine Shot code, or `bpmcam`: BPM or Eduard code.
- `energy`: 0..1.5, default 1.
- `lap_auto`, `lap`, `offset`, `beat_lock`: Machine Shot laps.
- `mirror`.
- Lights: `lights`, `trigger`, `color`, `power`.
- `drum`, `drum_preset`.
- `empty`, `cam`: Empty Camera.
- `line`: camera line uid.

Lines have `uid`, `name`, `group`, `mute` and `color_id`. Where cameras on different lines overlap, the one that started
latest is on; if two start together, the higher line wins.

---

## 13. (c) How Mixxer writes the camera into Blender

All of this happens in `sectioncams.apply` (3079-3246). There are no constraints and no drivers: only plain keys.

### 13.1 Camera objects (`_camera`, 2837-2853)

`CAM_MX_Shot` (perspective; also used for BPM and Eduard cameras), `CAM_MX_ShotFlat` (orthographic Machine Shots) and
`CAM_MX_ShotFisheye` (MF presets). Each is created as `bpy.data.cameras.new(name)` + `bpy.data.objects.new(name, cd)`,
linked to the orbit camera's collection, with:
- `cd.type = 'PERSP'` (or 'ORTHO');
- `cd.sensor_fit = 'HORIZONTAL'`, `cd.sensor_width = 36.0`, `cd.clip_start = 0.05`;
- `o.rotation_mode = 'QUATERNION'`, `o.hide_select = True`, `o['mixxer'] = 1`;
- `clip_end = min(5000, max(600, 3·max|location|))`.

### 13.2 Key times (`bpmcams.key_times`, `__init__.py:251-278`)

```python
def key_times(cuts, F0b, Fa, Fb):
    cs = sorted(int(c) + int(F0b) - 1 for c in cuts)          # cut scene frames
    cutset = set(cs)
    tau, const = [Fa - 0.25], [False]
    for F in range(int(Fa), int(Fb) + 1):
        tau += [float(F), F + 0.5]
        const += [False, False]
        last = F == Fb
        if last or (F + 1) in cutset:
            const[-1] = True                                    # F + 0.5: the old set-up's last key, CONSTANT
            if not last:
                tau.append(F + 0.75)                            # the new set-up as it starts
                const.append(False)
    out = []
    for t, c in zip(tau, const):
        pf = t - F0b + 1.0                                      # plan frame
        j = bisect.bisect_right(cs, t)
        if j < len(cs) and cs[j] - 0.5 < t < cs[j]:
            pf = cs[j] - F0b + 1.0                              # a key between the old set-up's last key and its cut
        out.append((float(t), float(pf), bool(c)))              #   takes the new set-up as it starts
    return out
```

`F0b` is the scene frame of plan frame 1; `Fa..Fb` are the scene frames that show this camera. With a cut at plan frame
12 and `F0b = 101`, the keys run (computed) `... (111.0, 11.0, lin), (111.5, 11.5, CONST), (111.75, 12.0, lin), (112.0, 12.0, lin) ...`.

With motion blur at shutter 0.5 and position CENTER, frame F samples F ± 0.25. No frame therefore mixes two set-ups.
This is checked by `tests/test_bpmcams.py:337-403` (11 sub-samples per frame).

### 13.3 Orientation (`bpmcams.view_quat`, `__init__.py:281-332`)

```text
d   = normalize(look)                       (zero -> (1,0,0))
up0 = reject(Z, d);  if |up0| < 0.25 and prev_up given: up0 = reject(prev_up, d)   # straight down: keep the last up (no spin)
if |up0| < 1e-6: up0 = reject(X, d)                                                 # straight down on the first key: up = front
up0 = normalize(up0);  right0 = d × up0
up  = normalize(up0 cos(roll) + right0 sin(roll))
r   = normalize(d × up)
camera matrix columns = (r, up, -d)  (the camera looks down its -Z)  -> quaternion (w, x, y, z), w >= 0
returns (q, up0)  -> pass up0 as prev_up to the next key
```

Roll convention (computed): a Mixxer roll of +θ rotates the camera by **-θ about its local +Z axis**. The camera body
turns clockwise as seen from behind it, so the picture turns counter-clockwise and the horizon rises to the right.
Eduard's poses use the opposite sign and are negated in `state()`. Roll is unbounded (MB16b reaches 720°), so key
quaternions, never Euler angles.

Checked in `tests/test_bpmcams.py:406-451`: 400 random views have forward = look, a level horizon at roll 0, and roll
exact to 1e-9. Straight down, the up vector is kept from the previous key.

### 13.4 Into the world (`_bpm_keys`, 2496-2527; `retime.to_world`, 286-313)

Each row is `(x, y, z, qw, qx, qy, qz, lens, 0, 0, 0, 0, 0)` in the subject frame. Then:

```python
def to_world(rows, base, heading, scale, mirror=False, distance=1.0, aim_z=0.0, floor=None):
    r = np.array(rows, dtype=np.float64, copy=True)
    if mirror:                                   # the move the other way round (left and right swapped)
        r[:, 1] = -r[:, 1]; r[:, 4] = -r[:, 4]; r[:, 6] = -r[:, 6]; r[:, 9] = -r[:, 9]
    if distance != 1.0:                          # camera's distance from the aim point (0, 0, aim_z) x distance
        c = np.array([0.0, 0.0, aim_z])
        r[:, 0:3] = c + (r[:, 0:3] - c) * distance
    ch, shh = math.cos(heading), math.sin(heading)
    x, y = r[:, 0].copy(), r[:, 1].copy()
    r[:, 0] = base[0] + scale * (ch * x - shh * y)
    r[:, 1] = base[1] + scale * (shh * x + ch * y)
    r[:, 2] = base[2] + scale * r[:, 2]
    qh = np.array([math.cos(heading / 2), 0.0, 0.0, math.sin(heading / 2)])
    r[:, 3:7] = quat_mul(np.broadcast_to(qh, (len(r), 4)), r[:, 3:7])
    ...
    if floor is not None:
        r[:, 2] = np.maximum(r[:, 2], floor)
    return r
```

For BPM cameras `scale = 1`, because the plan is already sized to the subject. `aim_z = subj.T0[2]` and `distance` is
the user's Distance knob (0.3-4, default 1). In Mixxer's stage the floor is `FLOOR_Z + 0.12` (`FLOOR_Z = -1.6`).

Optional bends, all off for fisheye cameras:
- Fit Shots to the Look (`_fit_rows`): turns each key up or down round the subject's centre into the Look's band of
  heights, with a soft edge of 3°; keeps facing Looks within a sector of their front; keeps the camera under the set's
  ceiling, sliding along the view and widening the lens. The lens stays the plan's for BPM cameras.
- Fly-through Looks (`fly_rows`, 2990-3036): the camera rides the tunnel axis. Azimuth becomes roll
  (`FLY_ROLL = 0.5`: a lap is half a roll), elevation becomes pitch (0.18), and framing offset becomes yaw (0.6).

### 13.5 F-curves (`_fcurve_keys` 2871-2890, `_key_camera` 2893-2921)

```python
def _fcurve_keys(idb, path, cols, times, const):
    fcs = bake._fcurves(idb)                    # Blender 5 layered actions: action slot -> channelbag.fcurves
    t = np.asarray(times, dtype=np.float32)
    interp = np.where(np.asarray(const, dtype=bool), 0, 1).astype(np.int32)    # CONSTANT, LINEAR
    ...
    for i in range(cols.shape[1]):
        fc = fcs.find(path, index=i)
        if fc is not None:
            fcs.remove(fc)
        fc = fcs.new(path, index=i)
        fc.keyframe_points.add(len(t))
        co = np.empty(2 * len(t), np.float32); co[0::2] = t; co[1::2] = cols[:, i]
        fc.keyframe_points.foreach_set('co', co)
        fc.keyframe_points.foreach_set('interpolation', interp)
        fc.update()
```

`_key_camera(cam, keys, any_dof)` keys:
- `location` (3 channels);
- `rotation_quaternion`, made continuous by `retime.continuous` (flips each key's sign to match the previous one, so
  there are no spins through 360);
- `data.lens`, or `data.ortho_scale` for orthographic cameras;
- `shift_x` and `shift_y` only when non-zero;
- `dof.focus_distance` and `dof.aperture_fstop` when the shot has depth of field.

`bake._fcurves(idb)` (`bake.py:87-98`):
`ad = idb.animation_data or idb.animation_data_create()`; create `ad.action` if missing; if `ad.action_slot is None`,
`slot = act.slots.new(id_type=idb.id_type, name=idb.name)`; then
`return bpy_extras.anim_utils.action_ensure_channelbag_for_slot(act, ad.action_slot).fcurves`.

### 13.6 Fisheye (`_fisheye`, 2530-2544)

```python
cd.type = 'PANO'
cd.panorama_type = 'FISHEYE_EQUISOLID'
cd.fisheye_lens = float(info.get('lens', 14.6))
cd.fisheye_fov = math.radians(float(info.get('fov', 180.0)))
cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36.0
```

This renders in Cycles only. Mixxer refuses to add an MF preset unless `scene.render.engine == 'CYCLES'`. The lens
F-curve is still keyed (24 mm), and EEVEE draws the camera as a plain wide lens.

### 13.7 Switching cameras (`markers`, 3328-3393)

- A timeline marker `'▶ <code>'` at each run's first frame with `m.camera = shot camera`.
- A marker `'◁ Orbit'` at `F1 + 1` back to the base camera (`CAM_Mixxer` or the scene's own).
- Another `'◁ Orbit'` at the song's start if the first run starts later, because Blender uses the left-most marker's
  camera for the frames before every marker.
- Your own camera markers inside a run are pointed at the shot camera while it is on and restored afterwards.
- `scene.camera` is set to the camera at the current frame.

### 13.8 Motion blur (`_motion_blur`, 3427-3447)

While any moving section camera exists:
- `r.use_motion_blur = True`;
- `r.motion_blur_shutter = 0.5` ("the Machine Shots' shutter");
- `r.motion_blur_position = 'CENTER'`.

The previous settings are saved in `scene['mx_shot_mb']` and restored when the cameras are removed.

### 13.9 Applying the Eduard shake

`ks = _ed_shake(ks, it, curve)`. For each key, take the shake value `v` at its rounded scene frame and set
`row[3:7] = qmul(row_quat, shake_quat(*shake_angles(t, v, phases(uid))))`.

---

## 14. Verification data and sample values

### 14.1 Golden plans (`tests/fixtures/beatloop_golden.json`, md5 `250f72036aa0b5e6196883d57fc8b53d`)

Top level: `{engine: "1.3", md5: <beatloop md5>, subjects, grids, plans}`.

Subjects (`[size, d0]`, built as `Subject(size, d0=d0, scale=1.0, machine=name)`):
- `KX033` [[4.416, 1.674, 2.82], 7.8]
- `SCL1000` [[2.755, 0.935, 1.42], 3.8]
- `E400AJPN` [[6.726, 1.5, 1.921], 6.7]

Grids:
- `"085"`, `"128"`, `"174"`: `{bpm, bars: 8}` → `Grid.steady(bpm, bars=8, fps=24)`.
- `"ramp"`: `{map: [[2, 95, 95], [6, 95, 185], [2, 185, 185]]}`.
- `"jump"`: `{map: [[4, 120, 120], [4, 180, 180]]}` → `Grid.tempo_map(map, fps=24)`.
- `"odd"`: `{beats: [...24 times...], downbeats: [0, 4, 8, 15, 19]}` → `Grid.from_beats` (bars of 4, 4, 7, 4).

Plans are keyed `"<code>_<grid>"`:
`{code, grid, machine, n, cuts, hits: [[frame(3dp), kind]], steps, camera, samples: [[f, px, py, pz, lx, ly, lz, roll, lens] × 27]}`.
Pass criteria (`tests/test_bpmcams.py:91-119`): `n`, cuts, hits and steps are equal, and every sample is within 1e-5.

### 14.2 Quick sanity values (computed)

Setup: `Subject((4.416, 1.674, 2.82), d0=7.8, scale=1.0, machine='KX033')`, `Grid.steady(128, bars=4, fps=24)`, 180
frames. Each row is `[f, pos x, y, z, look x, y, z, roll, lens]`:

```text
M240-3 cuts [12, 24, 35, 46, 57, 68, ...]
   [1, 0.0, -7.8, 1.0, -0.0, 7.8, 0.0, 0.0, 24.0]
   [12.5, 0.0989, 7.7994, 2.8, -0.0989, -7.7994, -2.4, 0.0, 22.0]
   [45, -12.8448, 0.8058, 1.3, 12.8448, -0.8058, -0.3, 0.0, 38.0]
   [180, -0.0, 7.8, 1.0, 0.0, -7.8, 0.0, 0.0, 24.0]
MB15 hits (1.0 whip) (12.25 whip) (34.75 snap) (46.0 whip) ...
   [1, 0.0, -7.15, 1.5, -0.0, 7.15, -0.5, 0.0, 22.0]
   [12.5, -1.9041, 6.1468, 0.7, 1.9041, -6.1468, 0.3, 24.0, 22.0]
   [45, -7.15, 0.0199, 1.5, 7.15, -0.0199, -0.5, 0.0, 22.0]
MB16b
   [12.5, 6.4078, -2.2534, 1.2725, -6.4078, 2.2534, -0.2725, 48.6468, 22.0]
   [90, 0.2134, 6.7891, 1.25, -0.2134, -6.7891, -0.25, 360.0, 22.0]
   [180, -0.2134, -6.7891, 1.25, 0.2134, 6.7891, -0.25, 720.0, 22.0]
MB17
   [1, 0.0, -6.0775, 4.836, -0.0, 6.0775, -3.836, 0.0, 22.0]
   [90, 0.0557, 4.4327, 0.35, -0.0557, -4.4327, 0.65, 19.9999, 22.0]
MB19
   [1, 0.0, -4.55, 0.4, -0.0, 4.55, 0.6, 16.0, 20.0]
   [45, 0.1305, 7.4736, 4.2897, -0.1305, -7.4736, -3.2897, 0.0012, 20.0]
MB20
   [1, 6.5325, 1.9766, 2.1, -6.5325, -1.9766, -1.1, -0.0, 20.0]
   [12.5, -1.4135, -6.4627, 1.8827, 1.4135, 6.4627, -0.8827, 4.1671, 20.0]
C15-10
   [1, 0.0007, -7.8, 1.0, -0.0007, 7.8, 0.0, 0.0, 24.0]
   [45, -4.8192, -0.4023, 0.3195, 4.8192, 0.4023, 0.597, 0.0, 18.0]
MF4
   [1, 0.0, -1.3485, 4.692, -0.0, 1.3485, -3.705, 0.0, 24.0]
   [12.5, 0.4309, -0.9735, 3.912, -0.4309, 0.9735, -2.925, 0.0, 24.0]
```

Also from `tests/test_bpmcams.py`:
- Energy 0.5 on MB2 at 128 bpm gives 35-65 % of the hits.
- Energy 1.5 on MB10 never gives more than one hit per beat.
- `beat_weight(plan, f, kind)`: cuts, downbeats and beat 4 are 1.0; other beats 0.6 (for the light sync).

---

## 15. Recommendations for Chimera3D

### 15.1 Module layout (engine-agnostic, GPL-3.0-or-later)

```text
chimera3d/cameras/
  beatloop.py      vendored verbatim (md5 9d7e3fe1063eb200b2e466db4e1c9b16), plus a GPL header noting its origin
  eduard.py        vendored verbatim (or minus telemetry())
  timing.py        beats_for, key_times, view_quat, bpm_subject copied from bpmcams/__init__.py; read Mixxer analysis.json
  catalog.json     agent-facing list (below)
  api.py           build_track(...) -> rows; world transform (mirror, heading, base, distance); FOV from lens
  blender_apply.py the Section 13 keying, for the Blender 5.2.2 extension and for Chimera3D's bpy-backed side
tests/fixtures/beatloop_golden.json   copied from Mixxer; tests rebuild all 210 plans to 1e-5
```

A suggested API:

```python
def camera_track(code, *, fps=24, bpm=None, offset_s=0.0, beats=None, downbeats=None, beats_per_bar=4,
                 start_bar=0, bars=8, subject_size=(L, W, H), subject_base=(x, y, z), heading_rad=0.0,
                 energy=1.0, mirror=False, distance=1.0, eduard_ctx=None):
    """-> {'frames': n, 'cuts': [...], 'hits': [...], 'camera': {'type': 'PERSP'|'FISHEYE', 'lens': ...},
           'keys': [{'t': scene_frame, 'constant': bool, 'pos': (x,y,z), 'quat': (w,x,y,z), 'target': (x,y,z),
                     'roll_deg': r, 'lens_mm': L, 'fov_h_deg': 2*atan(18/L)}]}"""
```

Steps:
1. Build the grid: `beats_for` → `Grid.from_beats` (or `Grid.steady` from bpm).
2. `subj = bpm_subject(size)`.
3. `plan = build(code, grid, subj, fps, energy, origin, frames)`. For an Eduard code, use `eduard.plan`.
4. For each `key_times(plan.cuts, F0b, Fa, Fb)`: `state(pf)` → `view_quat` (carrying `prev_up`) → `to_world`.

### 15.2 Which presets to port first (28 total, all from the two pure-Python files)

| Tier | Presets | Why |
|---|---|---|
| 1, the high-motion core (16) | **M240-3** Half-Bar Cuts, **M240-9** Ping-Pong Cuts, **MB8** Ping-Pong See-Saw, **MB7** 1-2-3-Cut, **MB15** Slingshot, **MB16b** Barrel Roll, **MB17** Spiral Dive, **MB18** Yo-Yo Blast, **MB19** Sky Drop, **MB20** Pendulum Wild, **M240-4** Whip Orbit, **MB2** Snap Orbit Low/High, **MB3** Whip Orbit Weave, **C15-10** Low and Close Loop, **ED2** Drop Punch, **ED6** Orbit Whip | Mixxer's own "fast" and drop/build pools plus the user's "Best" favourites; every move on the beat; covers cuts, whips, slingshot, roll, spiral, yo-yo, dive and pendulum |
| 2, extra motion types (8) | **MF4** Top-Down Spin, **MF6** Fisheye Drop (jumps on the 4s), **MF8** Ollie, **MF14** Crane Snaps (perspective fallback at 14-16 mm unless the renderer supports equisolid fisheye), **ED3** Rush In, **ED7** Ground Skim, **ED9** Fly Past, **ED10** Spiral In | top-down spin, hop, crane, and dolly/fly-through moves the BPM set lacks |
| 3, calm contrast (4) | **MB9** Handheld Float, **MB21** Tick Circle, **M60-2** Long Cuts, **ED5** Orbit Sway | intros and breaks; Auto needs a calm pool |

Plus Mixxer's rig orbit (Section 9) as the default "idle" camera: `360° in N bars` with kick punch and snare shake, and
the song-following AUTO orbit if sections are known. Because the files are vendored whole, the other 21 presets come
for free.

### 15.3 Agent-facing interface (small quantized models)

- **One verb, few knobs.** For example `c3d cam <CODE> --bars 8 [--bpm 128 | --analysis path] [--energy 1.0] [--mirror]`.
  The subject box, heading and base come automatically from the selected object's world bounding box (front = -Y by
  default, like Mixxer).
- **A catalogue an LLM can read in one go.** About 40 lines:
  `{code, name, what (≤ 15 words), pace: calm|medium|fast, motion: high|medium|low, kind: cuts|orbit|swing|spin|still|loop, fisheye: bool, avoid_bpm_bands: [...]}`.
  Generate it from `music_catalog.json` and `eduard.MOVES`.
- **A section helper.** `c3d cam-auto --sections sections.json` applies the Auto Shots rules from Section 11: pace
  pools, label-first, never the previous two, mirror alternating, a new camera every 8 bars, Energy 0.7 when felt in
  half time. The agent then does not have to choose 20 presets.
- **Outputs are deterministic**, with no randomness except Eduard's, which is seeded. Re-running gives identical keys,
  which makes it easy for an agent to verify.

### 15.4 Blender 5.2.2 extension side

Reproduce Section 13 exactly:
- a plain camera, `rotation_mode='QUATERNION'`, `sensor_fit='HORIZONTAL'`, sensor width 36;
- keys at `key_times` with CONSTANT on the last old key before each cut, LINEAR elsewhere;
- continuous quaternions;
- `data.lens` keyed;
- motion blur CENTER at 0.5;
- timeline markers if several cameras alternate;
- a PANO FISHEYE_EQUISOLID camera (14.6 mm, 180°) for MF presets, Cycles only.

Use the Blender 5 channelbag API (`action_ensure_channelbag_for_slot`). `tests/bl_bpmcams.py` shows the Blender-side
checks to copy: position to 1 mm, view and roll to 0.1°, the lens equal to the plan's, clean cuts, markers, motion blur.

### 15.5 Pitfalls found while reading

- **Frames.** Plan frame 1 is `grid.t[0]` (or `origin`), and `n = round(duration·fps)`. Keys need plan frames from
  about 0.75 to n + 0.5. `state()` handles values outside 1..n.
- **Cut spacing.** `cut_shot` raises `ValueError` if two set-ups are under 3 frames apart, which can happen at very
  high bpm or low fps. Catch it and fall back: lower the energy, or switch to a non-cut preset.
- **Downbeats must be ints** in `Grid.from_beats`. numpy ints must be converted (`make_grid` does this).
- **The beat grid must strictly rise**, with at least 2 times.
- **Unbounded roll.** MB16b and MF7b accumulate roll, and Eduard's underbelly spins. Store quaternions, not Euler
  angles, and flip signs for continuity.
- **Looking straight down.** MF4 and the TOP looks need the `prev_up` carry, or the camera spins.
- **Scale rule.** Use Mixxer's `bpm_subject` scale (half-diagonal 1.6-3.6 m → 1), not `Subject`'s default `R/2.4`.
  Otherwise the framing differs from what was reviewed.
- **Energy** changes how busy a preset is, never the tempo. It is clamped to 0..1.5. Phrase and cycle lengths scale by
  `2^(1-e)` and hit spacing by `4^(1-e)`.
- **Eduard randomness** uses Python's `random.Random`, a Mersenne Twister. Keep it in Python to stay identical.
- **No lens pumps by default.** If zoom punches are added (`beatcore.pulse`), make them opt-in.
- **Fisheye.** For engines without panoramic projection, MF presets need the perspective fallback, or should be
  excluded from Auto, as Mixxer excludes them outside Cycles.
- **Chaining.** Cut presets start and end on the standard whip at -90/+90 (`TH0/TH1`). Chaining cut presets back to
  back reads as one continuous whip, as in Mixxer.

---

## 16. License

- `LICENSE`: the GNU General Public License v3 text.
- `THIRD_PARTY_NOTICES.md`: "Mixxer's own code is GPL-3.0-or-later (see `LICENSE`)". The third-party items listed (the
  stem splitter networks under MIT, bass notes under Apache-2.0, ...) are not part of the camera code.
- `bpmcams/` and `shots/msk_kit/` carry no separate license headers. They are part of Mixxer and are "copies of the
  lab's" (the user's own Machine Shot Lab and Eduard Lab kits), so they are GPL-3.0-or-later as distributed.

Implications for Chimera3D:
1. Vendoring or porting `beatloop.py`, `eduard.py`, `bpmcams/__init__.py` helpers, `retime.py`, `drumcam.py` or the
   golden fixture makes those Chimera3D files GPL-3.0-or-later. Anything that combines with them into one program must
   be GPL-compatible. For the Blender extension this is natural, because Blender add-ons are GPL anyway.
2. If Chimera3D needs a different license, the copyright holder (the user, who owns both repos) can relicense their
   own code. A clean-room re-implementation from Sections 4-6 of this document is a second option, but it is weaker if
   it reproduces the same constants and structure.
3. Chimera's repo (`refs/chimera`) currently has no LICENSE file, so the choice is still open.

---

## Appendix A: all 369 Machine Shots

Generated from `shots/library.json`; titles and descriptions are verbatim. "Made on" is the review machine kind.

Motion rating (my rule, based on Mixxer's own tables):
- **H** for categories WHIP, DRONE, CUTS and MUSIC, and for any shot rated `high` in `AUTO_TIER` or in a Drum Cam
  `high` pool;
- **L** for shots rated only `low` there, and for LIGHTS shots (the camera is mostly slow while the lights move);
- **M** otherwise.

Counts: H 217, M 78, L 74.

### A.ORBIT Orbit (19 shots): Circles and arcs round the machine

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| O1 | Turntable 360 | 90 | - | excavator | L | Seamless Linear 360 loop at eye level. |
| O2 | S-Orbit 180 | 90 | - | boom lift | L | Side to side through the front on Hard S 2: slow ends, fast middle. |
| O2b | S-Orbit 180, Inverse | 90 | - | boom lift | M | Whips in from the side, almost hovers through the front, whips out (Inverse S 3). |
| O2b-1 | S-Orbit 180, Inverse, Sharper Ends | 90 | - | boom lift | M | Whips in and out at 6x average speed with a steady 0.3x drift through the front. |
| O2b-2 | S-Orbit 180, Inverse, Whip Ends | 90 | - | boom lift | H | An 8.5x whip in that is over in about ten frames, a long steady 0.4x glide, the same whip out. |
| O2b-3 | S-Orbit 180, Inverse, Sharper Ends, Push | 90 | - | boom lift | M | The 6x whip with a slow push in and back out through the front. |
| O2b-4 | S-Orbit 180, Inverse, Low and Wide | 90 | - | boom lift | M | A 7x whip from 1 m up on a 24 mm lens; steady 0.35x through the front. |
| O3 | Reveal Orbit | 90 | - | track loader | M | Opens mid-move from the rear quarter and slows onto the front three-quarter. |
| O4 | Helix Rise | 90 | - | boom lift | M | Orbits 180 deg while craning up; still moving at 8 % speed on the last frame. |
| O5 | Top-Down Push | 90 | - | track loader | M | Straight down, spinning and dropping in at an even zoom rate. |
| O6 | Spiral In | 90 | - | excavator | L | Linear orbit while pushing in at an even rate. |
| O7 | High Turntable 360 | 90 | - | boom lift | L | Seamless 360 loop from 30 deg above. |
| O8 | Helix Down | 90 | - | excavator | M | Spirals 180 deg down from a high rear angle to eye level. |
| A2 | Stop-Motion Orbit | 90 | - | track loader | M | A 100 deg orbit in 8 fps steps. |
| A8 | Pendulum Loop | 90 | - | boom lift | L | Swings back and forth round the machine, rising at each end of a swing; loops seamlessly. |
| A47-1 | Rollercoaster Orbit, Logo Slow-Down | 180 | - | boom lift | M | 180 frames: the rollercoaster orbit easing to a quarter speed each time it swings behind the lift onto the JLG logo. |
| A47-2 | Rollercoaster Orbit, Logo Dive | 180 | - | boom lift | M | 180 frames: one crest and one dive per lap, every dive landing slow and close on the logo behind the lift. |
| A48 | Yo-Yo Orbit | 180 | - | track loader | M | 180 frames: a full turn while blasting out to 13 m and diving back in four times; loops. |
| A48-6 | Yo-Yo Loop, Smooth | 180 | - | track loader | M | 180 frames: one smooth orbit of the loader with four yo-yos in and out, no cuts; loops. |

### A.PUSH Push (16 shots): Push in, pull out and punch in

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| P1 | Push-In | 90 | - | excavator | M | Machine to cab on Hard S 2, in ratio space: slow, fast, slow. |
| P2 | Rack Focus Slide | 90 | - | excavator | M | Low past the bucket teeth; focus pulls from the teeth to the cab. |
| P3 | Pull-Out Reveal | 90 | - | boom lift | L | Starts on the platform and backs out until the lift fills the frame, settling to 8 %. |
| P5 | Punch-In | 90 | - | excavator | H | Slow creep, fast punch with a small overshoot, then keeps creeping. |
| P7a | Detail Creep, front angle | 90 | - | excavator | L | 85 mm creep on the boom decal from 45 deg off the front. |
| P7b | Detail Creep, from behind | 90 | - | excavator | M | 85 mm creep on the boom decal, looking along the boom from behind. |
| P7c | Detail Creep, low angle | 90 | - | excavator | M | 85 mm creep on the boom decal from below. |
| A1 | Corkscrew Push | 90 | - | excavator | M | Pushes in while the frame rolls from a Dutch angle to level. |
| A7 | Pulse Push | 90 | - | excavator | M | Pushes in four beats with holds between. |
| A7b | Pulse Pull | 90 | - | excavator | M | A7 in reverse: pulls back from tight in four beats with holds between. |
| A45-1 | Bucket Push Past | 90 | - | excavator | M | 14 mm skimming past the bucket and turning to look back up the arm to the cab. |
| A45-2 | Bucket Edge Push Past | 90 | - | track loader | M | 14 mm skimming past the bucket corner and turning to look back along the arms. |
| A45-3 | Push Past, Bucket to Back | 180 | - | track loader | M | 180 frames, 14 mm: past the bucket corner, down the whole side half a metre off and round the back, looking back along it. |
| A45-4 | Push Past, Arm and Over | 180 | - | excavator | M | 180 frames, 14 mm: past the bucket, up the arm and boom, over the cab roof and down the other side. |
| A45-5 | Push Past, Platform to Logo | 180 | - | boom lift | M | 180 frames, 14 mm: past the platform rail, along the jib and the JLG logo on the counterweight, round the back. |
| H1 | Handheld Float | 90 | - | track loader | M | Slow push with handheld shake on the camera rotation (Shake 2). |

### A.SLIDE Slide (15 shots): Tripod, slider, crane and fly-by moves

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| T1 | Slow Pan | 90 | - | boom lift | L | Tripod pan from the platform to the counterweight. |
| T2 | Parallax Slider | 90 | - | excavator | L | Long-lens slide with two posts wiping past close to the lens. |
| T3 | Tilt-Up Reveal | 90 | - | excavator | M | From the tracks up to the boom and cab roof, slowly. |
| T4 | Crane Up | 90 | - | track loader | L | Starts above the roof, rises and pulls back on one curve. |
| T5 | Fly-By | 90 | - | boom lift | M | Straight-line pass down the side, camera locked on the machine. |
| T6 | High Pass | 90 | - | excavator | M | Drone pass high and off to the side, looking down. |
| T7 | Wipe Reveal | 90 | - | track loader | M | Slides out from behind a wall to reveal the machine. |
| T8 | Crane Down | 90 | - | boom lift | L | Comes down from high to a low hero angle on Glide 2. |
| T9 | Tilt-Down Reveal | 90 | - | excavator | M | Starts in the dark above the machine and tilts down onto it. |
| A6 | Ground Skim | 90 | - | boom lift | M | 16 mm, 18 cm off the floor, skimming past at speed. |
| A14 | Boom Ride | 90 | - | excavator | M | Rides along the boom from over the cab down to the bucket. |
| A15 | Doors | 90 | - | track loader | M | Pushes through a slit between two dark panels. |
| A23 | Rise Over Wall | 90 | - | excavator | M | Cranes up over a wall to reveal the machine. |
| A34 | Boom Climb | 90 | - | excavator | M | Shoots up beside the arm from floor level, crests the boom and rises to a high three-quarter. |
| A42-4 | Track Creep, Settle and Look Up | 90 | - | excavator | M | A burst and settle along the track, lifting a little and tilting up to the cab as it slows. |

### A.WHIP Whip (33 shots): Fast whips, snaps and slingshots

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| W1 | Whip Orbit, High | 90 | - | boom lift | H | O2b-4's timing on a high orbit: whips in from the side 40 deg above the lift, drifts over the front, whips out. |
| W2 | Whip Orbit, Worm's Eye | 90 | - | excavator | H | The whip orbit from 30 cm off the floor on a 16 mm lens, looking up at the excavator. |
| W3 | Whip Orbit, Round the Back | 90 | - | track loader | H | The whip orbit round the back of the loader instead of the front. |
| W4 | Whip Orbit, 270 | 90 | - | boom lift | H | Three quarters of a turn on the whip timing: in at the rear quarter, a long drift through the front, out at the other rear quarter. |
| W5 | Whip Crane Up | 90 | - | excavator | H | The whip timing on a crane: whips up off the floor, slows to a drift rising past the cab, whips up to almost top-down. |
| W6 | Whip Crane Down | 90 | - | track loader | H | The reverse: whips down from above, drifts down the side, whips down to the floor. |
| W7 | Whip Orbit, Dipping | 90 | - | boom lift | H | The whip orbit on a tilted path: high at both ends, dipping to 10 deg as it drifts through the front. |
| W8 | Whip Pedestal | 90 | - | excavator | H | A straight rise in front of the excavator on the whip timing: whips up off the floor, drifts, whips up to 7 m. |
| W9 | Whip Slide, Front | 90 | - | excavator | H | A straight slide across the front of the excavator on the whip timing, aim locked on it. |
| W10 | Whip Truck, Side | 90 | - | boom lift | H | A truck along the side of the lift on the whip timing, the aim sliding along with it. |
| W11 | Whip Push-In | 90 | - | track loader | H | A push-in on the whip timing: rushes in, creeps through the middle, rushes in again to the bucket. |
| W12 | Whip Pull-Out | 90 | - | excavator | H | The reverse: rushes back from close on the bucket, creeps, rushes out to 15 m. |
| W13 | Whip Orbit, Rolling | 90 | - | excavator | H | The low whip orbit with a roll that whips in and out with it: tilted at the ends, level through the front. |
| W14 | Whip Orbit, High to Low | 90 | - | track loader | H | The whip orbit dropping from 35 deg to the floor as it goes round, the lens tightening a little. |
| W15 | Whip Spin, Top Down | 90 | - | boom lift | H | Straight down from 12 m, the frame spinning 180 deg on the whip timing. |
| W16 | Whip Orbit, Rising Diagonal | 90 | - | excavator | H | The whip orbit on a rising diagonal: low at the rear quarter, high at the other front quarter. |
| A3 | Whip-In | 90 | - | boom lift | H | Whips 110 deg onto the machine, overshoots and settles, with a light handheld float. |
| A24 | Slingshot Orbit | 90 | - | excavator | H | Winds up, slingshots 220 deg round the machine and brakes straight into a slow drift. |
| A24-6 | Slingshot Orbit, Harder | 90 | - | excavator | H | A quick wind-up, then a 276 deg whip in 26 frames that dips low and banks 28 deg, braking into a drift. |
| A39-1 | Snap Orbit, 360 Loop | 90 | - | boom lift | H | Four fast snaps with drifting holds make exactly one turn; each snap pushes in and the hold eases out; loops. |
| A39-4 | Snap Orbit, 360 Loop, Long | 180 | - | excavator | H | 180 frames: six snaps make one seamless turn, alternately pushing in and stepping up, then pulling out. |
| A39-5 | Snap Orbit, Loader Loop | 90 | - | track loader | H | Four snaps make one turn round the loader, stepping between low and high on each snap; loops. |
| A39-7 | Snap Orbit, Eight Snaps | 180 | - | boom lift | H | 180 frames: eight 43 deg snaps make one turn round the lift, pushing in and out alternately; loops. |
| A39-8 | Snap Orbit, Crane Steps | 180 | - | track loader | H | 180 frames: six snaps round the loader that also jump between low and near top-down angles; loops. |
| A50 | Slingshot Loop | 180 | - | excavator | H | 180 frames: two slingshot whips, each winding up, whipping a full turn and braking into a drift; loops. |
| A50-1 | Slingshot Loop, Loader | 180 | - | track loader | H | 180 frames: two slingshots round the loader, each winding up to 7 m and whipping a full turn at 3.2 m; loops. |
| A50-2 | Slingshot Loop, Rise and Dive | 180 | - | boom lift | H | 180 frames: the slingshot with height, each wind-up rising to 5.5 m and each whip diving to 1 m; loops. |
| A50-3 | Slingshot Loop, Triple | 180 | - | excavator | H | 180 frames: three quicker slingshots, wind, whip, drift every 60 frames; loops. |
| A50-4 | Slingshot Loop, Reverse Punch | 180 | - | excavator | H | 180 frames: the slingshot the other way round, a lens punch as each whip lands; loops. |
| A50-5 | Slingshot Loop, Three Whips | 180 | - | track loader | H | 180 frames: three slingshot whips round the loader, each with a quick wind-up; loops. |
| A50-6 | Slingshot Loop, Punch | 180 | - | excavator | H | 180 frames: the slingshot round the excavator, each whip landing on a lens punch; loops. |
| A50-7 | Slingshot Loop, Low, Other Way | 180 | - | boom lift | H | 180 frames: the slingshot round the lift the other way round, whipping 40 cm off the floor; loops. |
| A50-8 | Slingshot Loop, High Throw | 180 | - | track loader | H | 180 frames: a bigger throw, winding up to 4.5 m high and 9 m out and whipping 30 cm off the floor; loops. |

### A.DRONE Drone (49 shots): FPV dives, laps and drone spins

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| A9 | Banked Swoop | 90 | - | excavator | H | Swoops 130 deg round the machine, dipping low and banking into the turn. |
| A9b | Barrel Roll | 90 | - | excavator | H | Starts far out and high, dives in close while rolling a full 360 deg, easing into a slow pan. |
| A25-1 | FPV Dive, Keeps Moving | 90 | - | boom lift | H | Drone dive from 26 m, pulls out low into a banking curve and keeps moving. |
| A25-2 | FPV Dive, Flying Exit | 90 | - | boom lift | H | The drone dive exiting fast, still banked a little. |
| A25-3 | FPV Dive, Other Side | 90 | - | boom lift | H | The drone dive onto the other front corner, ending at half speed. |
| A26-1 | Spiral Rush, Early Peak | 90 | - | track loader | H | 360 deg spiral down and in, fastest early, then a long slow-down. |
| A26-2 | Spiral Rush, Glide | 90 | - | track loader | H | The spiral at full speed from frame 1, slowing all the way. |
| A26-3 | Spiral Rush, Burst Reverse | 90 | - | track loader | H | The spiral the other way, with the strongest start. |
| A27-1 | Rocket Rise, Faster | 90 | - | excavator | H | Rockets straight up in about 30 frames looking down; the machine shrinks to a toy. |
| A27-2 | Rocket Rise, Spin Up | 90 | - | excavator | H | Rockets up even faster and higher, the frame spinning up with the rise. |
| A27-3 | Rocket Drop | 90 | - | excavator | H | Drops from straight above down to ground level. |
| A29 | Strafe Run | 90 | - | excavator | H | Low fast strafe past the machine with pillars whipping past the lens. |
| A30 | Close Pass, Exit | 90 | - | track loader | H | FPV pass skimming the side, shooting out past the front and slowing, looking back. |
| A30-3 | Close Pass, Smooth Curl | 90 | - | track loader | H | FPV pass skimming the side and curling round the front on a curvature-smooth path. |
| A30-4 | Close Pass, Smooth Curl, Centred | 90 | - | track loader | H | The smooth curl, the aim easing back so the loader ends centred. |
| A32-1 | Dive Over, Extended | 180 | - | excavator | H | 180 frames: the drone dives in from 14 m behind, pulls out low in front and flies a full lap round the machine. |
| A32-5 | Dive and Double Lap | 180 | - | track loader | H | 180 frames: dives in, two laps spiralling up round the loader at 13-15 m/s, climbs out; natural bank. |
| A32-6 | Dive and Lap, Nose Ahead | 180 | - | track loader | H | 180 frames: the dive and lap flown like a real FPV quad, looking partly ahead so the loader rides off-centre and the bank reads as a roll. |
| A33 | Carve | 90 | - | boom lift | H | Racing-drone carve: a hard banked 195 deg turn round the lift, dropping from 7 m to 1.5 m. |
| A35 | Dronie Blast | 90 | - | track loader | H | Blasts back and up from close on the bucket to 17 m out and 8.5 m up. |
| A36-1 | Chase Orbit, Loop | 90 | - | track loader | H | Low, leaning chase orbit: one full turn at an even speed, bobbing twice; loops. |
| A36-2 | Chase Orbit, Weave Loop | 90 | - | track loader | H | The chase loop weaving in close and high, then wide and low, twice per lap; loops. |
| A36-3 | Chase Orbit, Excavator Loop | 90 | - | excavator | H | The chase loop round the excavator, low, 5 m out, a full turn in 90 frames. |
| A36-4 | Chase Orbit, Double Lap | 180 | - | track loader | H | 180 frames: two laps spiralling up from a low close lap into a high wide one and back down; loops. |
| A36-5 | Spin Loop, Excavator Spiral | 180 | - | excavator | H | 180 frames: two laps round the excavator spiralling from a low close lap to a high wide one and back; loops. |
| A36-6 | Spin Loop, Tilted Lap | 180 | - | boom lift | H | 180 frames: two laps on a tilted circle, dipping low past the platform and rising high over the counterweight; loops. |
| A36-7 | Spin Loop, Triple | 180 | - | track loader | H | 180 frames: three laps, breathing in close and out wide on every lap; loops. |
| A36-8 | Spin Loop, Swoop | 180 | - | excavator | H | 180 frames: two laps that swoop to 40 cm off the floor in front of the bucket and climb to 3.5 m behind the cab; loops. |
| A36-9 | Drone Spin Loop, Low and High | 180 | - | track loader | H | 180 frames: a drone circuit, one low lap on an oval climbing into a high lap and diving back; banks like a real drone; loops. |
| A36-11 | Drone Spin Loop, Figure Eight | 180 | - | excavator | H | 180 frames: a drone figure eight round the two ends of the excavator, crossing over the middle at 4.5 m; loops. |
| A36-12 | Drone Spin Loop, Nose Ahead | 180 | - | track loader | H | 180 frames: two fast drone laps looking partly ahead, the loader riding off-centre, the bank a real roll; loops. |
| A37-1 | Sky Drop, Fast Exit | 90 | - | boom lift | H | Dives from 19 m, skims past the machine and keeps its speed, curving out past the back. |
| A37-2 | Sky Drop, Carve Back | 90 | - | boom lift | H | The dive and skim, then a hard banked carve round the back and a run down the far side. |
| A37-4 | Sky Drop, Fast Exit, Faster In | 90 | - | boom lift | H | Drops from 25 m at 21 m/s, skims past the machine and slows steadily to 11 m/s on the way out. |
| A37-5 | Sky Drop, Carve Back, Faster In | 90 | - | boom lift | H | The fast drop from 23 m/s and a hard banked carve round the back at 13-16 m/s. |
| A37-7 | Sky Drop, Twice | 180 | - | boom lift | H | 180 frames: the fast drop and carve-back, then it climbs out over the lift and drops in again from the other side. |
| A40 | Vortex | 90 | - | track loader | H | A 450 deg spiral pushing in from 15 m to 3.9 m, rolling into the spin. |
| A45-7 | Drone Inspection, Loader | 270 | - | track loader | H | 270 frames: swoops in and inspects the loader at half a metre, over the roof and back round the front, then rises away over the rear three-quarter. |
| A45-8 | Drone Inspection, Excavator | 270 | - | excavator | H | 270 frames: up close round the excavator: the bucket, up the arm past the logo, over the top, down the cab, round the counterweight and along the tracks. |
| A45-9 | Drone Inspection, Lift | 270 | - | boom lift | H | 270 frames: up close round the lift: the platform, along the jib and boom, the hood, round the wheels and back over the platform. |
| A45-10 | Drone Inspection, Loader, Over and Under | 270 | - | track loader | H | 270 frames: from high behind the loader down over the roof to the bucket, a slalom round the teeth, low down the side, round the back and up and over again. |
| A45-11 | Drone Inspection Loop, Excavator | 270 | - | excavator | H | 270 frames: a drone inspection up close round the excavator, bucket, arm, logo, boom, cab, counterweight and tracks, back into its start; loops. |
| A45-12 | Drone Inspection Loop, Excavator, From Above | 270 | - | excavator | H | 270 frames: the excavator inspection the other way round, down the boom to the bucket, low along the tracks and up past the cab; loops. |
| A45-13 | Drone Inspection Loop, Loader | 270 | - | track loader | H | 270 frames: across the bucket of the loader, down the left side, round the back, over the roof and down the right front corner; loops. |
| A45-14 | Drone Inspection Loop, Lift | 270 | - | boom lift | H | 270 frames: past the platform, along the boom, round the hood and the wheels, and up over the boom back to the platform; loops. |
| A46 | Racetrack Loop | 180 | - | boom lift | H | 180 frames: a drone lap round the machine, close pass, wide banked turn, high run, low hairpin; loops. |
| A49 | Barrel Roll Loop | 180 | - | track loader | H | 180 frames: two laps weaving up and down with a full barrel roll on each; loops. |
| A54 | Runway Rush | 180 | - | excavator | H | 180 frames: down a runway of floor lights, over the cab as the top light bangs on, a carve round the front into black; loops. |
| A54-4 | Runway Rush, Glass Pillars, Clean End | 180 | - | excavator | H | 180 frames: the runway rush between see-through pillars, ending in one smooth carve round the front that pulls away and rises into the black. |

### A.LENS Lens (15 shots): Focus pulls, dolly zooms and lens tricks

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| P4 | Dolly Zoom | 90 | - | track loader | M | The machine holds its size while the background stretches away. |
| P6 | Vertigo Push | 90 | - | excavator | M | Reverse dolly zoom: pushes in while zooming out. |
| A10 | Focus Reveal | 90 | - | track loader | M | Opens on pure blur and racks into focus while drifting round. |
| A10b | Focus Snap, Gentle | 90 | - | excavator | M | Low angle: a light blur that clears slowly over 40 frames. |
| A10d | Focus Push, Glide | 90 | - | excavator | M | Pushes in on the bucket, already moving on frame 1; a light blur clears by about f35. |
| A11 | Overhead Vertigo | 90 | - | excavator | M | Top-down dolly zoom: drops in while the lens widens, turning slowly. |
| A11b | Vertigo Swing-Down | 90 | - | excavator | M | Dolly zoom that swings from straight down to a low three-quarter. |
| A11c | Worm Vertigo | 90 | - | boom lift | M | From the floor: a 16 mm looming view flattens into a 60 mm profile. |
| A21 | Tilt-Shift Orbit | 90 | - | track loader | L | High orbit with a wide aperture: a light miniature look. |
| A28-4 | Crash Zooms, Natural, Loop | 90 | - | boom lift | H | Crash zooms and pans between parts, operated like a person, handheld; loops seamlessly. |
| A28-5 | Crash Zooms, Light Loop | 90 | - | boom lift | M | The crash-zoom loop with a calmer operator and softer slams. |
| A44-1 | Close Dolly Zoom, Orbit | 90 | - | excavator | M | Dolly zoom on the cab from 14 mm while the camera swings 55 deg round it. |
| A44-2 | Close Dolly Zoom, Crane | 90 | - | excavator | M | Dolly zoom on the cab while craning from 1.2 m to 4.2 m to look down on it. |
| A44-3 | Close Dolly Zoom, Platform | 90 | - | boom lift | M | Dolly zoom on the lift platform from the rail, swinging round as it pulls back. |
| O9 | Dolly Zoom Orbit | 90 | - | boom lift | L | Dolly zoom while drifting round: the background swings and stretches. |

### A.LIGHTS Lights (59 shots): Light reveals and moving lights

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| A5 | Light Sweep | 90 | - | track loader | L | A strip light slides across the machine in the dark. |
| A12 | Rim Light Rise | 90 | - | excavator | L | Silhouette against a warm light rising behind the machine. |
| A12b | Rim Light Orbit Loop | 90 | - | excavator | L | One warm light circles the machine; seamless loop. |
| A12c | Rim Light Breathe Loop | 90 | - | excavator | L | Rim lights rise and sink with a breathing camera; seamless loop. |
| A12d-1 | Rim Light Profile, With the Light | 90 | - | boom lift | L | Side profile; the camera trucks the same way as a white strip light travelling behind the lift. |
| A12d-3 | Rim Light Profile, Rise | 90 | - | boom lift | L | Side profile; trucking with the strip light, the camera rises and pushes in. |
| A12e | Twin Light Orbit Loop | 90 | - | excavator | L | Warm and cool lights circle half a turn apart; seamless loop. |
| A12f | Counter-Orbit Loop | 90 | - | excavator | L | Camera and light circle in opposite directions; seamless loop. |
| A12g | Sundial Loop | 90 | - | excavator | L | A high light circles overhead, the shadow swings round; seamless loop. |
| A13 | Shadow Reveal | 90 | - | boom lift | L | White soft light: tilts up the long shadow to the machine, focus following. |
| A13b | Shadow Reveal, High Light | 90 | - | boom lift | L | A13 with the light set higher: crisper shadows, nothing behind. |
| A13c-1 | Shadow Reveal, Spotlight f/2.8 | 90 | - | excavator | L | A soft white spotlight; dolly zoom up the shadow from the floor with a light blur (f/2.8). |
| A13c-2 | Shadow Reveal, Spotlight f/5.6 | 90 | - | excavator | L | The spotlight shadow reveal with a little blur (f/5.6). |
| A13c-3 | Shadow Reveal, Spotlight, No Blur | 90 | - | excavator | L | The spotlight shadow reveal with everything sharp. |
| A17 | Scan Line, Lights Up | 90 | - | excavator | L | A line of light scans down the machine in the dark, then hands over to the studio light coming up. |
| A18 | Lights On | 90 | - | track loader | L | Studio lights switch on one by one with a flicker. |
| A18b-1 | Lights On, Runway, Light Only | 90 | - | excavator | L | Pools of warm light pop onto the floor in pairs along the machine, no fixtures; the camera trucks along. |
| A18b-3 | Lights On, Runway, Crane | 90 | - | excavator | L | Square floor panels light up in pairs; the camera cranes up so the runway reads from above. |
| A18b-13 | Lights On, Ring, Glass Pillars | 90 | - | excavator | L | A ring of floor lights comes on round the excavator and see-through pillars of light rise from them; you see the excavator through the glow. |
| A18b-15 | Lights On, Converge, Glass Pillars | 90 | - | excavator | L | See-through pillars of light climb up in four pairs as the camera cranes down onto the excavator. |
| A18b-19 | Lights On, Ring, Warehouse Light | 90 | - | excavator | L | The floor lamps come on round the excavator in turn and stay on, then a big white warehouse light above clunks on with a flash and a flicker. |
| A18c | Lights On, Overhead Grid | 90 | - | boom lift | L | Overhead grid switches on from the centre out while the camera cranes down. |
| A18d-1 | Lights On, Orbit, Flicker Out | 90 | - | track loader | L | Each light switches on as the circling camera passes it; all four flicker out together, ending black. |
| A18d-2 | Lights On, Orbit, One by One | 90 | - | track loader | L | Each light flickers on as the camera passes, then they flicker out one by one. |
| A18d-3 | Lights On, Orbit, Brownout | 90 | - | track loader | L | Circling the other way and higher; the lights come on as it passes, then the power sags, surges and dies. |
| A18d-4 | Lights On, Orbit, Ring of Six | 90 | - | track loader | L | Almost a full circle past six soft lights that come on as it passes, then all flicker out together. |
| A18d-5 | Lights On, Orbit, Tall Strips | 90 | - | track loader | L | Circling the other way, low, past four tall strip lights; they flicker out one by one. |
| A18d-7 | Lights On, Orbit, Ring of Six, 360 | 90 | - | track loader | L | A18d-4 as a full turn: six lights come on as it passes and flicker out, black at both ends, so it loops. |
| A18d-8 | Lights On, Orbit, Tall Strips, 360 | 90 | - | track loader | L | A18d-5 as a full turn the other way, low past four tall strips, looping through black. |
| A19c | Searchlight Hunt | 90 | - | excavator | L | The beam circles in over the dark floor, finds the machine, and the camera rushes in. |
| A51-1 | Headlight Lap, Flashlight | 180 | - | excavator | L | 180 frames: two drone laps in a dark room lit only by a torch on the drone, a soft beam with a dim spill; loops. |
| A51-10 | Torch Flight, Out and Back | 270 | - | excavator | L | 270 frames, not a loop: in the dark, the torch lap turns and flies down a hall of pillars, swings round 30 m out and rushes back up the middle and over the excavator. |
| A51-11 | Torch Flight, Pillar Hall | 270 | - | track loader | L | 270 frames, not a loop: the torch searches a dark hall of pillars, finds the loader, sweeps round its front and backs away into the dark. |
| A51-12 | Torch Lap, Wide Swing | 180 | - | track loader | L | 180 frames: a torch lap that hugs the loader on one side and swings 12 m out past pillars on the other; loops. |
| A51-13 | Torch Lap, Lift, Two Rings | 180 | - | boom lift | L | 180 frames: two torch laps round the lift in the dark, one close and low, one wide and high; loops. |
| A52 | Strobe Pass | 180 | - | boom lift | L | 180 frames: out of black, strobes stutter the machine into view for a fast pass, then strobe out; loops. |
| A53 | Light Chase Orbit | 180 | - | track loader | L | 180 frames: two fast laps in the dark with floor lights flaring as the drone passes, a comet chasing round; loops. |
| A53-1 | Light Chase, Excavator | 180 | - | excavator | L | 180 frames: two fast laps round the excavator in the dark, a ring of floor lights flaring as the drone passes; loops. |
| A53-2 | Light Chase, Lift Oval | 180 | - | boom lift | L | 180 frames: the light chase on a drone oval round the lift, the lamps following the drone round; loops. |
| A53-3 | Light Chase, Head-On | 180 | - | track loader | L | 180 frames: the comet of floor lights races round against the drone, sweeping past it four times a lap; loops. |
| A53-4 | Light Chase, Two Rings | 180 | - | track loader | L | 180 frames: a floor ring and a floating ring of lights, the chase climbing with the drone; loops. |
| A53-5 | Light Chase, Inverse S | 180 | - | track loader | L | 180 frames: the light chase on Inverse S quarter turns, the comet speeding up and slowing with the orbit; loops. |
| A53-6 | Light Chase, Cuts | 180 | - | track loader | L | 180 frames: four whip set-ups in the dark, lamps flaring with each whip and flashing on at every cut; loops. |
| A53-8 | Light Chase, Six Cuts | 180 | - | boom lift | L | 180 frames: six whip set-ups round the lift with an oval of lamps and a flash of light at every cut; loops. |
| A53-9 | Light Chase From Above, Inverse S | 180 | - | track loader | L | 180 frames: the Inverse S orbit under a ring of lights above the loader, each flaring as the drone whips past; loops. |
| A53-10 | Light Chase From Above, Excavator | 180 | - | excavator | L | 180 frames: two fast laps round the excavator under a ring of fourteen lights that flare overhead as the drone passes; loops. |
| A53-11 | Light Chase From Above, Lift Oval | 180 | - | boom lift | L | 180 frames: the drone oval round the lift under an oval of lights above; loops. |
| A53-12 | Light Chase From Above, Head-On | 180 | - | track loader | L | 180 frames: the comet of lights above races against the drone, sweeping past it four times a lap; loops. |
| A53-14 | Light Chase From Above, Two Heights | 180 | - | track loader | L | 180 frames: a low inner ring and a high outer ring of lights above the loader; the chase climbs to the high ring when the drone is high; loops. |
| A53-15 | Light Rain | 180 | - | boom lift | L | 180 frames: thirty-eight narrow shafts of light angled in at the lift from above, each flaring as the drone passes; loops. |
| A53-16 | Light From Above, Pulse | 180 | - | excavator | L | 180 frames: one big light above the excavator swells on every whip and dims on the slow corners, with a faint ring chasing round; loops. |
| A53-17 | Light Chase, Floor to Above | 180 | - | track loader | L | 180 frames: each floor lamp round the loader flares, then the light above it echoes a few frames later; loops. |
| A53-19 | Scanning Lights From Above | 180 | - | boom lift | L | 180 frames: four searchlights above sweep circles across the floor, crossing the lift, as the drone laps it twice; loops. |
| A53-20 | Light From Above, Breathing Ring | 180 | - | track loader | L | 180 frames: the whole ring above the loader stays on, each light swelling as the drone comes near; loops. |
| A53-21 | Light Cuts From Above, Lift | 180 | - | boom lift | L | 180 frames: six whip set-ups round the lift, the lights above flaring with each whip and flashing on at every cut; loops. |
| A53-22 | Light Cuts From Above, Loader | 180 | - | track loader | L | 180 frames: four whip set-ups round the loader, a burst of light from above at every cut; loops. |
| A53-25 | Light Cuts, All Flash, Lift | 180 | - | boom lift | L | 180 frames: every light above the lift flashes on together at each cut and fades as the next whip comes in; loops. |
| A53-26 | Light Cuts, All Flash, Loader | 180 | - | track loader | L | 180 frames: the loader cuts with the whole ring above flashing at every cut; loops. |
| A53-32 | Light Cuts, Lift, Cool Light | 180 | - | boom lift | L | 180 frames: the lift cuts lit from above in a cooler white, with a faint light always on above the lift; loops. |

### A.CUTS Cuts (72 shots): Cut sequences: every cut hides in a whip

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| C4-2 | Whip, Crane Over Lap | 180 | - | excavator | H | 180 frames, starts and ends on the whip; a full lap at a steady pace, craning up to 5.6 m over the excavator and back down. |
| C4-3 | Whip, Crane Over Twice | 180 | - | excavator | H | 180 frames, starts and ends on the whip; two crane-overs on a steady lap round the excavator. |
| C5-2 | Whip, Dolly Zoom, Even | 90 | - | boom lift | H | Starts and ends on the whip; the dolly zoom out and back in on the lift as one even move. |
| C5-3 | Whip, Dolly Zoom, Orbiting | 90 | - | boom lift | H | Starts and ends on the whip; out to 50 mm quickly, holds the flat look while it keeps orbiting, then back in slowly. |
| C6-2 | Whip, Wide Push, Orbiting | 90 | - | boom lift | H | Starts and ends on the whip; a 14 mm push in on the lift that starts out of the whip while the orbit keeps going. |
| C7-2 | Whip, Long Lens, Orbiting | 90 | - | boom lift | H | Starts and ends on the whip; the 55 mm look on the platform on a slow, steady orbit. |
| C8 | Whip, Crash Zoom | 90 | - | boom lift | H | Starts and ends on the whip; a crash zoom to 70 mm on the console in four frames, a hold, and a crash back out. |
| C9-2 | Whip, Floor Skim, Orbiting | 90 | - | track loader | H | Starts and ends on the whip; drops to 18 cm on 18 mm straight out of the whip and keeps orbiting low. |
| C10-2 | Whip, Top Down, Spinning | 90 | - | track loader | H | Starts and ends on the whip; rises to look straight down on the loader and keeps orbiting, so it spins below. |
| C12 | Whip, Spiral Lap | 90 | - | track loader | H | Starts and ends on the whip; an extra lap in the middle rising to 2.4 m and closing in. |
| C12-2 | Whip, Spiral Lap, Seamless | 90 | - | track loader | H | A seamless loop of one turn on the whip, spiralling up to 2.4 m round the loader. |
| C12-3 | Whip, Two Spirals, Seamless | 180 | - | track loader | H | 180 frames: two spiralling turns round the loader, seamless at the loop on the whip. |
| C12-4 | Whip, Slow Spiral, Seamless | 180 | - | track loader | H | 180 frames: one slower turn with a single big spiral up to 3.2 m, seamless at the loop. |
| C13-3 | Whip, Barrel Roll, Seamless | 90 | - | excavator | H | A seamless loop of one turn round the excavator with a barrel roll in the middle, the loop point at whip speed. |
| C13-4 | Whip, Roll, 270 Orbit | 90 | - | excavator | H | Starts and ends on the whip; a slower 270 deg lap round the excavator through a full barrel roll. |
| C13-5 | Whip, Roll 270, Out Sideways | 90 | - | excavator | H | Starts and ends on the whip; the picture rolls 270 deg and whips out on its side, so the whip streaks up the frame. |
| C15 | Whip, Tilt Up the Arm | 90 | - | excavator | H | Starts and ends on the whip; drops low and close and tilts up from the tracks to the top of the boom. |
| C15-3 | Whip, Low and Close, Lap | 180 | - | excavator | H | 180 frames: a full low, close lap round the excavator, the aim travelling over the machine; seamless loop. |
| C15-5 | Whip, Low and Close, Loader | 90 | - | track loader | H | Starts and ends on the whip; 30 cm up on 18 mm round the loader, tilting from the tracks up over the hood. |
| C15-6 | Whip, Low and Close, Bobbing Through | 90 | - | excavator | H | Starts and ends on the whip; low and close round the excavator, the tilt rocking up and down right through both whips. |
| C15-8 | Whip, Low and Close, Loader, Beat Snaps | 96 | - | track loader | H | 96 frames on a 120 bpm beat: low and close round the loader, a 36 deg snap on every beat, the tilt rocking once a bar; starts and ends on the whip. |
| C15-9 | Whip, Low and Close, Loader, Half-Bar Whips | 96 | - | track loader | H | 96 frames on a 120 bpm beat: low and close round the loader, an 80 deg whip on beats 1 and 3, diagonal with the tilt; starts and ends on the whip. |
| C15-10 | Whip, Low and Close, Loader, Beat Snaps, Loop | 192 | - | track loader | H | 192 frames on a 120 bpm beat, a seamless loop: C15-8 low and close round the loader, a 36 deg snap on every beat and the whip at the loop point on the downbeat, the tilt rocking once a bar. |
| C15-11 | Whip, Low and Close, Loader, Half-Bar Whips, Loop | 192 | - | track loader | H | 192 frames on a 120 bpm beat, a seamless loop: C15-9 low and close round the loader, an 80 deg whip on beats 1 and 3 and the loop whip on the downbeat. |
| C16 | Whip, Bucket Orbit | 90 | - | excavator | H | Starts and ends on the whip; the orbit centre slides onto the bucket and circles it tight. |
| C17-3 | Whip, Three Snaps | 90 | - | boom lift | H | Starts and ends on the whip; three 40 deg snaps round the lift with a steady drift between, never stopping. |
| C17-4 | Whip, Two Snaps, Smooth Run Out | 90 | - | boom lift | H | Starts and ends on the whip; two snaps round the lift, then a steady drift straight into the whip out. |
| C20-2 | Whip, Step Up and Fly Out | 90 | - | boom lift | H | Starts and ends on the whip; two steps up the lift, then it flies out high and wide and whips out from up there. |
| C20-3 | Whip, Four Steps and Fly Out | 180 | - | boom lift | H | 180 frames: four steps up the side of the lift, then a long fly-out up to 9 m, whipping out high. |
| C21-2 | Whip, Push Past, Kept Going | 90 | - | track loader | H | Starts and ends on the whip; close and low past the bucket at a steady pace through the whole middle. |
| C21-3 | Whip, Close Lap, Seamless | 180 | - | track loader | H | 180 frames: the close, low pass taken all the way round the loader; seamless loop. |
| C22-2 | Whip, Low Truck, Kept Going | 90 | - | track loader | H | Starts and ends on the whip; the low truck across the front of the loader runs the whole middle while the orbit creeps on. |
| C23-2 | Whip, Spiral Climb Away | 90 | - | track loader | H | Starts and ends on the whip; climbs away in a spiral that keeps orbiting, then dives back into the whip. |
| C23-3 | Whip, Climb Away, Seamless | 90 | - | track loader | H | The climb away and dive back in as a seamless loop of one turn round the loader. |
| C25 | Whip Cut, Rear High | 90 | - | excavator | H | Whips out of the front into a cut, whips in high round the back, whips out into the standard end (cut fixed in round 12). |
| C26-2 | Whip Cut, Floor, Fixed | 90 | - | boom lift | H | Starts and ends on the whip, cutting on the whip into a set-up down at the floor and back out (cut fixed in round 12). |
| C27 | Whip Cut, Bucket | 90 | - | track loader | H | Cuts on the whip to a close set-up on the bucket at 28 mm, then back to the standard end (cut fixed in round 12). |
| C31-2 | Whip, Floor Dolly Zoom, Even | 90 | - | track loader | H | Starts and ends on the whip; the floor dolly zoom peaking early and easing back over 30 frames while it orbits. |
| C31-3 | Whip, Floor Dolly Zoom, Into the Whip | 90 | - | track loader | H | Starts and ends on the whip; the floor dolly zoom held late and released into the whip out. |
| C32-2 | Whip, Under the Arm, Kept Going | 90 | - | excavator | H | Starts and ends on the whip; low and close under the arm on 16 mm through the whole middle, still orbiting. |
| C32-3 | Whip, Under the Arm, Wider Sweep | 90 | - | excavator | H | Starts and ends on the whip; under the arm with a wider, faster sweep, the aim sliding from the boom to the cab. |
| C33-2 | Whip, Low Lap, Smooth | 180 | - | excavator | H | 180 frames: the low lap round the excavator, the whip settling straight onto the lap speed and the drop to the floor eased in. |
| C34-2 | Whip, High Lap, Smooth | 180 | - | excavator | H | 180 frames: the high lap round the excavator, the whip settling straight onto the lap speed and the climb eased over longer. |
| C35 | Whip, Rising Arc Lap | 180 | - | excavator | H | 180 frames, starts and ends on the whip; a lap on an arc, up to 4.5 m and out wide halfway round. |
| C36-3 | Whip, Barrel Roll Lap, Seamless | 180 | - | excavator | H | 180 frames: two turns round the excavator with the roll stretched over the middle; a seamless loop on the whip. |
| C38 | Whip, Three Snap Punches | 180 | - | boom lift | H | 180 frames, starts and ends on the whip; three snaps of about 115 deg round the lift, each landing on a punch. |
| C39 | Whip, Punch then Dolly Zoom | 180 | - | boom lift | H | 180 frames, starts and ends on the whip; lands on a punch, then a slow dolly zoom out to 48 mm and a rush back in. |
| C41-2 | Whip Cuts, Six, Fixed | 180 | - | track loader | H | 180 frames: six whip set-ups cut into each other round the loader, starting and ending on the whip (cuts fixed in round 12). |
| C42-2 | Whip Cuts, Four, Fixed | 180 | - | track loader | H | 180 frames: four whip set-ups cut into each other round the loader, starting and ending on the whip (cuts fixed in round 12). |
| C44-2 | Whip Cuts, Lens Ladder, Fixed | 180 | - | track loader | H | 180 frames: whip cuts down a ladder of lenses on the loader, starting and ending on the whip (cuts fixed in round 12). |
| C48 | Whip, Telephoto Lap | 180 | - | boom lift | H | 180 frames, starts and ends on the whip; backs out to 19 m on a 60 mm lens and laps the lift with the floor compressed. |
| A16 | Sizzle Cuts | 90 | - | excavator | H | Nine angles, ten frames each, cut from one camera; loops on a hard cut. |
| A16b | Rhythm Cuts | 90 | - | boom lift | H | Twelve angles, each cut shorter than the last. |
| A16c | Detail Cuts | 90 | - | track loader | H | Long-lens close-ups with very shallow focus, cut on the beat. |
| A16d | Whip Cuts | 90 | - | excavator | H | Six angles joined by whip pans; every cut hides in the blur. |
| A38-1 | Hard Cut Rush, Whip Through | 90 | - | excavator | H | Four set-ups cut together, each on an Inverse S: whips in, settles, whips out; cuts at full speed. |
| A38-2 | Hard Cut Rush, Whip Pans | 90 | - | excavator | H | The four set-ups on Inverse S 3 with a whip pan into and out of every cut. |
| A38-3 | Hard Cut Rush, Loop | 180 | - | excavator | H | 180 frames: six whip-through set-ups sweeping the same way; the last whips into the first, so it loops. |
| A38-6 | Cut Loop, Four Fast | 90 | - | boom lift | H | Four quick whip-through set-ups (22-23 frames each) round the lift; loops. |
| A38-7 | Cut Loop, Three, Whip Pans | 90 | - | excavator | H | Three whip-through set-ups on harder whips (Inverse S 3) with a whip pan through every cut; loops. |
| A38-9 | Cut Loop, Six, Lift | 180 | - | boom lift | H | 180 frames: six whip-through set-ups round the lift; loops. |
| A38-11 | Cut Loop, Six, Whip Pans | 180 | - | excavator | H | 180 frames: six set-ups on Inverse S 3 with a whip pan through every cut, the loop point too. |
| A38-12 | Cut Loop, Three, No Stall | 90 | - | excavator | H | Three set-ups cut whip into whip, each drifting through its middle at 0.45x the average speed so it never stalls; loops. |
| A38-15 | Cut Loop, Nine, Abstract | 180 | - | excavator | H | 180 frames: nine abstract set-ups cut on the whips round the excavator: Dutch tilts, a near top-down, a worm's-eye, long-lens sweeps and close passes; loops. |
| A38-16 | Cut Loop, Nine, Abstract, Loader | 180 | - | track loader | H | 180 frames: the nine abstract set-ups cut on the whips, on the loader; loops. |
| A38-17 | Cut Loop, Three, Loader, Forward Cuts | 90 | - | track loader | H | Three whip set-ups round the loader, every cut landing further round the orbit so no cut repeats a view; loops. |
| A38-18 | Cut Loop, Three, Loader, Harder Whips | 90 | - | track loader | H | The forward-cut loop on the loader with harder whips (3.4x the average speed through every cut) and slow glides between; loops. |
| A38-19 | Cut Loop, Six, Loader, Forward Cuts | 180 | - | track loader | H | 180 frames: six whip set-ups round the loader, each keeping its height and lens, every cut landing further round; loops. |
| A38-20 | Cut Loop, Six, Loader, Harder Whips | 180 | - | track loader | H | 180 frames: the six set-up loader loop with harder whips through every cut and slow glides between; loops. |
| A48-4 | Dronie Cuts | 180 | - | track loader | H | 180 frames: eight dronie blasts from eight sides, each cut at full speed back to close on the next side; loops. |
| A48-5 | Yo-Yo Cuts, Drastic | 180 | - | track loader | H | 180 frames: eight sides 135 deg apart round the loader, every cut jumping from far and high to close and low. |
| H2 | Cut Sequence | 90 | - | boom lift | H | Hard cuts between four set-ups from one camera. |

### A.FLAT Flat (31 shots): Orthographic: no perspective

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| X1 | Iso Turntable, Inverse S | 90 | - | track loader | L | Orthographic at the isometric angle: one Inverse S lap round the loader that slows on every three-quarter view; loops. |
| X2 | Iso Snaps | 90 | - | excavator | M | Orthographic: four 90 deg snaps between the isometric views of the excavator, with a gentle zoom in on each; loops. |
| X3 | Plan View Spin | 90 | - | boom lift | M | Orthographic, straight down like a blueprint: the lift spins under the camera, slowing and zooming in through the middle; loops. |
| X4 | Side-Scroller | 90 | - | track loader | L | Orthographic side-scroller: a flat side view slides along the loader, turning from the front three-quarter to the rear. |
| X5 | Iso Detail Punches | 90 | - | excavator | M | Orthographic: an isometric drift round the excavator that eases in on the bucket, the logo and the cab. |
| X6 | Map Pan | 90 | - | boom lift | M | Orthographic: a strategy-game pan across the lift, corner to corner, turning as it goes. |
| X7 | Iso Bank | 90 | - | track loader | M | Orthographic: two isometric laps round the loader on Inverse S quarter turns, banking into every whip; loops. |
| X8-2 | Flat to Deep, Smooth | 90 | - | excavator | M | The dolly zoom from a flat 600 mm look to deep 18 mm on the excavator, eased through one smooth move. |
| X9 | Drawing Views | 180 | - | boom lift | M | 180 frames, orthographic: the views of a technical drawing of the lift, snapping from one to the next; loops. |
| X10 | Ortho Cut Set | 180 | - | track loader | M | 180 frames, orthographic: six set-ups cut whip into whip round the loader, from isometric to top-down to close on the bucket; loops. |
| X11 | Ortho Light Chase | 180 | - | boom lift | M | 180 frames, orthographic: the floor-light chase round the lift in the dark, seen as an isometric view; loops. |
| X12 | Spiral Up and Over | 180 | - | excavator | M | 180 frames, orthographic: two laps round the excavator spiralling up from a low side view to straight overhead and back; loops. |
| X13 | Ortho Cut Loop, Nine, Abstract | 180 | - | excavator | M | 180 frames, orthographic: the nine set-up abstract cut loop round the excavator, angles, Dutch tilts and whips; loops. |
| X14 | Ortho Cut Loop, Nine, Abstract, Loader | 180 | - | track loader | M | 180 frames, orthographic: the nine abstract set-ups round the loader; loops. |
| X15 | Ortho Cut Loop, Nine, Abstract, Lift | 180 | - | boom lift | M | 180 frames, orthographic: the abstract cut loop built for the lift, plan view, flat elevations and tilted passes; loops. |
| X16 | Ortho Cut Loop, Nine, Drawing Angles | 180 | - | excavator | M | 180 frames, orthographic: quarter-turn set-ups on pure drawing angles (isometric, plan, flat elevation), cut on the whips; loops. |
| X17 | Ortho Slingshot, Three Whips | 180 | - | track loader | M | 180 frames, orthographic: three slingshots round the loader, winding up high and wide and whipping flat and close, heavy blur on the whips; loops. |
| X17-2 | Ortho Slingshot, 120 bpm | 192 | - | track loader | M | 192 frames, orthographic, on a 120 bpm beat: four slingshots round the loader, the fastest point of every whip on the downbeat, heavy blur; loops. |
| X17-4 | Ortho Slingshot, Sharp Snaps | 180 | - | track loader | M | 180 frames, orthographic: X17 with no motion blur, every frame of the whips sharp; loops. |
| X17-5 | Ortho Slingshot, Clean Snaps, Steady | 180 | - | track loader | M | 180 frames, orthographic: X17's slingshots round the loader with a short clean blur, the camera keyed 8 times a frame so every whip stays steady; loops. |
| X19 | Ortho Slingshot, Low, Other Way | 180 | - | boom lift | M | 180 frames, orthographic: the lift slingshot the other way round, whipping through a flat view just above the floor; loops. |
| X20-3 | Ortho Slingshot, High Throw, Steady | 180 | - | track loader | M | 180 frames, orthographic: X20's high throw round the loader, steady between the snaps, the dive onto the flat view eased; loops. |
| X21 | Flat to Deep and Back, Lap | 270 | - | excavator | M | 270 frames: a full lap that unfolds from flat 600 mm into deep 18 mm on the excavator and folds back to flat; loops. |
| X22 | Deep to Flat | 270 | - | track loader | M | 270 frames: opens deep on 14 mm right behind the loader and pulls all the way back to a flat 800 mm view. |
| X23 | Flat to Deep, Spiral Up | 270 | - | boom lift | M | 270 frames: a flat 600 mm side view of the lift that spirals up and in to a steep, deep 16 mm look down the boom. |
| X24 | Vertigo Lap, Twice | 270 | - | excavator | M | 270 frames: the vertigo effect breathing twice on a lap round the excavator, 20 mm to 240 mm, the machine the same size throughout; loops. |
| X25 | Flat to Deep, Low | 270 | - | track loader | M | 270 frames: the flat-to-deep zoom at floor level on the loader, the floor grid fanning out under it. |
| X26 | Flat to Deep, Straight Down | 270 | - | boom lift | M | 270 frames: a flat plan view of the lift from high above coming down to 16 mm, the boom rising toward the lens. |
| X28 | Deep on the Bucket to Flat Iso | 270 | - | track loader | M | 270 frames: deep and close on the bucket of the loader on 14 mm, pulling out to a flat 600 mm isometric view. |
| A4 | Isometric Orbit | 90 | - | excavator | M | Orthographic, isometric angle, turning slowly. |
| A11d | Isometric Melt | 90 | - | track loader | M | A flat isometric view melts into a 16 mm close-up at the same size. |

### A.MUSIC Music (60 shots): Cut on the beat at 60, 120 or 240 bpm

| Code | Title | Frames | Tempo | Made on | Motion | Description (verbatim, library.json "desc") |
|---|---|---|---|---|---|---|
| M60-2 | 60, Half-Bar Cuts | 192 | 60 | track loader | H | 192 frames on a 60 bpm beat: a whip cut on beats 1 and 3 round the loader, four set-ups of two beats. |
| M60-3 | 60, Beat Cuts | 192 | 60 | boom lift | H | 192 frames on a 60 bpm beat: a whip cut on every beat, eight set-ups of one beat each. |
| M60-5 | 60, Bar Cut | 192 | 60 | excavator | H | 192 frames on a 60 bpm beat: one whip cut on the downbeat of bar 2 on the excavator, the second bar settling from high to standard. |
| M60-6 | 60, Whip on the Beat | 192 | 60 | track loader | H | 192 frames on a 60 bpm beat: no cuts, an orbit round the loader that whips past on every beat and slows between; loops. |
| M60-7 | 60, Beat Cuts, Excavator | 192 | 60 | excavator | H | 192 frames on a 60 bpm beat: a whip cut on every beat round the excavator, eight set-ups of a beat. |
| M60-8 | 60, Bar Cut, Beat Snaps | 192 | 60 | track loader | H | 192 frames on a 60 bpm beat: a whip cut on each downbeat and a 70 deg whip round the loader on beats 2, 3 and 4. |
| M60-9 | 60, Half-Bar Cuts, Snap Between | 192 | 60 | boom lift | H | 192 frames on a 60 bpm beat: a whip cut on beats 1 and 3 round the lift and a snap on beats 2 and 4. |
| M60-10 | 60, Build-Up | 192 | 60 | boom lift | H | 192 frames on a 60 bpm beat: one set-up for bar 1, a half bar, then a cut on each of the last two beats (lift). |
| M60-12 | 60, Lamp Chase on the Beat | 192 | 60 | excavator | H | 192 frames on a 60 bpm beat: a 70 deg whip round the excavator on every beat and the floor lamp it lands by flickers on and glows for the beat; loops. |
| M60-13 | 60, Flicker From Above | 192 | 60 | track loader | H | 192 frames on a 60 bpm beat: a whip cut on every beat round the loader while lights above flicker on with each beat and hang on before they fade. |
| M60-15 | 60, Flash From Above | 192 | 60 | boom lift | H | 192 frames on a 60 bpm beat: hidden lights above the lift flash on every beat and fade across the second; a whip cut on every beat. |
| M60-16 | 60, Chase From Above | 192 | 60 | excavator | H | 192 frames on a 60 bpm beat: a 70 deg whip round the excavator on every beat while a hidden light above swings round the other way; loops. |
| M60-17 | 60, Tubes From Above | 192 | 60 | track loader | H | 192 frames on a 60 bpm beat: a whip cut on every beat round the loader under hidden tubes that flicker on and hang on before they fade. |
| M60-18 | 60, Halo Chase | 192 | 60 | track loader | H | 192 frames on a 60 bpm beat: a 70 deg whip round the loader on every beat and the hidden backlight opposite the camera glows up; loops. |
| M60-19 | 60, Kick and Snare Lights, Ping-Pong | 192 | 60 | excavator | H | 192 frames on a 60 bpm beat: ping-pong cuts a beat long round the excavator, camera-side lights on 1 and 3, behind on 2 and 4, a tick on every 8th. |
| M60-20 | 60, Ping-Pong Lights, Low | 192 | 60 | boom lift | H | 192 frames on a 60 bpm beat: low ping-pong cuts round the lift, a beat each, the hidden light swapping sides of the frame on every beat. |
| M120-3 | 120, Beat Snaps | 192 | 120 | boom lift | H | 192 frames on a 120 bpm beat: two set-ups cut on bar 3, the orbit snapping round on every beat between. |
| M120-5 | 120, Bar Cuts | 192 | 120 | track loader | H | 192 frames on a 120 bpm beat: a whip cut on every downbeat round the loader, nothing else moving on the beat. |
| M120-6 | 120, Half-Bar Cuts | 192 | 120 | excavator | H | 192 frames on a 120 bpm beat: a whip cut on beats 1 and 3 round the excavator, eight set-ups of two beats. |
| M120-7 | 120, Bar Cuts, Close and Wide | 192 | 120 | excavator | H | 192 frames on a 120 bpm beat: a whip cut on every downbeat between standard, close and high wide set-ups on the excavator. |
| M120-8 | 120, Beat Cuts | 192 | 120 | excavator | H | 192 frames on a 120 bpm beat: a whip cut on every beat round the excavator, sixteen set-ups of 12 frames. |
| M120-9 | 120, Build-Up | 192 | 120 | track loader | H | 192 frames on a 120 bpm beat: one set-up for bar 1, two for bar 2, a cut on every beat in bar 3, one long set-up to land on (loader). |
| M120-10 | 120, Bar Cuts, Beat Snaps | 192 | 120 | boom lift | H | 192 frames on a 120 bpm beat: a whip cut on each downbeat round the lift and a 40 deg snap on beats 2, 3 and 4. |
| M120-11 | 120, Snap Orbit | 192 | 120 | track loader | H | 192 frames on a 120 bpm beat: no cuts, a 40 deg snap round the loader on every beat, two laps; loops. |
| M120-13 | 120, Lamp Chase on the Beat | 192 | 120 | track loader | H | 192 frames on a 120 bpm beat: a 40 deg snap round the loader on every beat and the floor lamp it lands by flickers on, a chase of lamps following it round; loops. |
| M120-14 | 120, Flicker From Above | 192 | 120 | boom lift | H | 192 frames on a 120 bpm beat: a whip cut on every beat round the lift while white lights above flicker on like fluorescent tubes, a third at a time, all of them on the downbeat. |
| M120-16 | 120, Flash From Above | 192 | 120 | excavator | H | 192 frames on a 120 bpm beat: hidden soft lights high above the excavator flash on every beat, brightest on the downbeat; a cut every bar. |
| M120-17 | 120, Chase From Above | 192 | 120 | track loader | H | 192 frames on a 120 bpm beat: a 40 deg snap round the loader on every beat while hidden lights above flicker on one a beat, stepping round the other way; loops. |
| M120-18 | 120, Tubes From Above | 192 | 120 | boom lift | H | 192 frames on a 120 bpm beat: a whip cut on every beat round the lift under hidden tubes flickering on, a third at a time, all of them on the downbeat. |
| M120-19 | 120, Halo Chase | 192 | 120 | excavator | H | 192 frames on a 120 bpm beat: a 40 deg snap round the excavator on every beat and the hidden light opposite the camera fires, outlining it; loops. |
| M120-20 | 120, Kick and Snare Lights, Loop | 192 | 120 | track loader | H | 192 frames on a 120 bpm beat: C15-10's loop with hidden lights on the camera's side on 1 and 3, behind the loader on 2 and 4, and a tick on every 8th; loops. |
| M120-21 | 120, Ping-Pong Lights | 192 | 120 | boom lift | H | 192 frames on a 120 bpm beat: ping-pong cuts every half bar round the lift while hidden lights swap from the left of the frame to the right on every beat. |
| M240-3 | 240, Half-Bar Cuts | 192 | 240 | boom lift | H | 192 frames on a 240 bpm beat: a whip cut on beats 1 and 3 of every bar, sixteen set-ups of 12 frames. |
| M240-4 | 240, Whip on the Half Bar | 192 | 240 | excavator | H | 192 frames on a 240 bpm beat: no cuts, three laps that whip past every two beats and slow between; loops. |
| M240-5 | 240, Bar Cuts | 192 | 240 | excavator | H | 192 frames on a 240 bpm beat: a whip cut on every downbeat round the excavator, eight set-ups of a bar. |
| M240-6 | 240, Two-Bar Cuts | 192 | 240 | track loader | H | 192 frames on a 240 bpm beat: a whip cut every two bars round the loader. |
| M240-7 | 240, Half-Bar Cuts, Loader | 192 | 240 | track loader | H | 192 frames on a 240 bpm beat: a whip cut on beats 1 and 3 round the loader, sixteen set-ups of 12 frames. |
| M240-8 | 240, Build and Drop | 192 | 240 | excavator | H | 192 frames on a 240 bpm beat: cuts on the bar, then the half bar, then two bars on every beat, dropping into one long set-up (excavator). |
| M240-9 | 240, Ping-Pong Cuts | 192 | 240 | boom lift | H | 192 frames on a 240 bpm beat: a whip cut on beats 1 and 3 round the lift, every set-up whipping the other way round from the last. |
| M240-10 | 240, Ping-Pong, Excavator | 180 | 240 | excavator | H | 180 frames on a 240 bpm beat: ping-pong cuts round the excavator, fifteen half-bar set-ups, each whipping the other way round from the last. |
| M240-11 | 240, Ping-Pong, Loader | 180 | 240 | track loader | H | 180 frames on a 240 bpm beat: the ping-pong round the loader, a whip cut every half bar, the direction flipping at every cut. |
| M240-12 | 240, Ping-Pong, Low, Lift | 180 | 240 | boom lift | H | 180 frames on a 240 bpm beat: the ping-pong round the lift kept low (floor, low hero, close and Dutch set-ups). |
| M240-14 | 240, Ping-Pong, Bars to Half Bars | 180 | 240 | track loader | H | 180 frames on a 240 bpm beat: four bars cut on the bar, then the ping-pong doubles to the half bar (loader). |
| M240-16 | 240, Ping-Pong, Pairs | 180 | 240 | boom lift | H | 180 frames on a 240 bpm beat: ping-pong in pairs round the lift, two set-ups one way, then two the other. |
| M240-17 | 240, Ping-Pong, Pendulum | 180 | 240 | track loader | H | 180 frames on a 240 bpm beat: the ping-pong round the loader with the picture tilting 16 deg the way each set-up whips, like a pendulum. |
| M240-18 | 240, Ping-Pong, See-Saw | 180 | 240 | excavator | H | 180 frames on a 240 bpm beat: the see-saw ping-pong round the excavator, high whipping one way, down at the floor whipping back. |
| M240-19 | 240, Ping-Pong, Close and Wide | 180 | 240 | track loader | H | 180 frames on a 240 bpm beat: the ping-pong round the loader, close one way and far out the other. |
| M240-23 | 240, Ping-Pong 270, Loader | 270 | 240 | track loader | H | 270 frames on a 240 bpm beat: a bar, then twenty half-bar ping-pong set-ups round the loader, three beats to finish. |
| M240-24 | 240, Ping-Pong 270, Lift | 270 | 240 | boom lift | H | 270 frames on a 240 bpm beat: the long ping-pong round the lift, low and high views in turn. |
| M240-27 | 240, Ping-Pong 270, Pendulum | 270 | 240 | boom lift | H | 270 frames on a 240 bpm beat: the pendulum ping-pong round the lift, each whip tilting the picture its way. |
| M240-28 | 240, Ping-Pong 270, See-Saw | 270 | 240 | excavator | H | 270 frames on a 240 bpm beat: the see-saw ping-pong round the excavator, high one way, at the floor the other. |
| M240-30 | 240, Beat Flash | 192 | 240 | track loader | H | 192 frames on a 240 bpm beat: a ring of floor lamps round the loader strobing on every beat, brightest on each downbeat, with a cut every bar. |
| M240-31 | 240, Lamp Chase on the Beat | 192 | 240 | boom lift | H | 192 frames on a 240 bpm beat: a 30 deg snap round the lift on every beat and the floor lamp it lands by flickers on, three laps; loops. |
| M240-32 | 240, Flicker From Above, Ping-Pong | 192 | 240 | excavator | H | 192 frames on a 240 bpm beat: ping-pong cuts round the excavator under lights above flickering on every beat, all of them on the downbeat. |
| M240-34 | 240, Flash From Above | 192 | 240 | track loader | H | 192 frames on a 240 bpm beat: hidden lights above the loader strobing on every beat, brightest on each downbeat; a cut every bar. |
| M240-35 | 240, Chase From Above | 192 | 240 | boom lift | H | 192 frames on a 240 bpm beat: a 30 deg snap round the lift on every beat while hidden lights above step round the other way; loops. |
| M240-36 | 240, Tubes From Above, Ping-Pong | 192 | 240 | excavator | H | 192 frames on a 240 bpm beat: ping-pong cuts round the excavator under hidden tubes flickering on every beat, all of them on the downbeat. |
| M240-37 | 240, Halo, Pendulum | 192 | 240 | track loader | H | 192 frames on a 240 bpm beat: the pendulum ping-pong round the loader with a hidden backlight firing on every beat. |
| M240-38 | 240, Kick and Snare Lights, See-Saw | 192 | 240 | excavator | H | 192 frames on a 240 bpm beat: the see-saw ping-pong round the excavator, hidden lights on the camera's side on 1 and 3 and behind it on 2 and 4. |
| M240-39 | 240, Ping-Pong Lights, Low | 192 | 240 | boom lift | H | 192 frames on a 240 bpm beat: the low ping-pong round the lift, hidden lights swapping from the left of the frame to the right on every beat. |
