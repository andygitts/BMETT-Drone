# Field test plan

This plan sets out how we measure whether the detector helps a responder see
where to look first. It doesn't test whether the tool makes decisions, because
it doesn't make any. It only flags people and hazards with a confidence value.
An area with no flag is never reported as "safe".

**Model under test:** `weights/bmett_v1.pt`, run with `infer/detect.py` at its
defaults (960 px, `--conf 0.10`, `--unknown-below 0.40`,
`--stationary-seconds 5`). Write down the exact settings and the commit hash
for every session.

## 1. What we measure

| Metric | Definition | Why it matters |
|---|---|---|
| **Detection rate** (recall) | Of the people actually in a sampled frame, the share covered by a solid (not "unknown") person box | A missed person is the costliest failure |
| **Detection rate incl. unknown** | The same, counting dashed "unknown" boxes too | Shows how much the "unknown" display rescues |
| **False positives per minute** | Solid boxes on things that aren't people or hazards, per minute of video | Too many false alarms and responders stop trusting the tool |
| **Count accuracy** | On-screen `People:` count minus the true number in frame, averaged over sampled frames (also report the mean absolute error) | Shows whether the head count can be relied on |
| **CHECK FIRST accuracy** | Of the people told to keep still, the share marked CHECK FIRST within 10 s, and the number of moving people wrongly marked | The stationary flag is the main "look here" cue |
| **Hazard detection** | For each staged hazard, whether it was boxed with the right class, and its best confidence | |

**How to score:**
- **Sampling:** take one frame per second from each clip.
- **Ground truth:** a team member who did not run the detector marks every person in those frames. Use the field sheet (who was where, in which pose) plus the raw video.
- **What counts as detected:** a person counts as detected if a box covers most of their body.
- **Scoring by hand:** at 40–60 m people are only a few pixels tall, so judge by eye rather than by an IoU cut-off. Note any borderline cases.

## 2. Test matrix

Fly each **altitude** × **pose** combination, as a 30 s hover with the camera
pointing straight down (gimbal −90°). Then repeat it with the gimbal at about
−45°.

| | Standing | Walking | Sitting | Lying | Partly hidden¹ |
|---|---|---|---|---|---|
| **~20 m** | ☐ | ☐ | ☐ | ☐ | ☐ |
| **~40 m** | ☐ | ☐ | ☐ | ☐ | ☐ |
| **~60 m** | ☐ | ☐ | ☐ | ☐ | ☐ |

¹ Partly hidden means under a tree's edge, behind a vehicle or wall, or under a
tarp with legs showing. Note roughly how much of each person shows.

- **Volunteers:** use at least 3, in different clothing, including one dull or
  green outfit, which is the hard case.
- **Tracking:** put several poses in one shot, and record who is where on the
  field sheet.
- **"Stays still" check:** in every clip, one volunteer must keep still for the
  whole hover. That's the CHECK FIRST test. At least one other person should
  keep moving.
- **Repeats:** if time allows, repeat in a second session with different light
  (midday and late afternoon), since shadows change the results a lot.

### Staged hazards (safe stand-ins only)

| Hazard | Stand-in | Expected now |
|---|---|---|
| Water | A blue or grey tarp laid flat, about 3×4 m, plus a real puddle or pond if one is nearby | **Not detected.** There's no water training data yet. Record it anyway as a baseline |
| Rubble | A pile of loose bricks, broken boards and branches, about 2 m across | **Not detected.** There's no rubble training data yet |
| Fire | **No real fire.** Show a photo or video of fire on a tablet or laptop held up to the camera | Shows whether the fire class works at all from above. Not a realistic test |
| Smoke | **None staged.** Don't use smoke grenades or smoke machines. Count smoke only if it turns up naturally (e.g. a permitted controlled burn seen from a distance) | — |

## 3. No-drone baseline

For the people tests, also record how a person on the ground does without the
drone. This tells us whether the drone saves time.

- **Setup:** a team member who doesn't know the layout stands at the edge of
  the test area and has 60 s to count and point out every volunteer.
- **What to record:** their count, who they missed, and how long it took to
  find each person.
- **Compare with the drone:** set that against the detector's count and
  detection rate in the same layout, plus how long it took the drone operator
  to point everyone out using the `infer/detect.py` window.

Skip the baseline for the hazard stand-ins. A tarp is obvious from the ground,
so it tells us nothing.

## 4. Safety and permissions

- **Drone rules:** fly within the drone rules that apply to us: Transport Canada
  rules for drones under 250 g, plus McMaster's own rules for flying on campus.
  Check both before the session and record who checked. Keep the drone in
  visual line of sight, never over people who aren't part of the test, and
  never over roads.
- **Volunteers:** all volunteers must agree to be filmed. Ask the supervisor
  whether filming people for research needs McMaster ethics (REB) approval.
- **Staged hazards:** no open flame, no smoke devices, and the rubble pile only
  on ground we're allowed to use. Clear it away afterwards.
- **Spotter:** one person is safety spotter only. They don't fly or score.

## 5. On the day

1. Write on the field sheet: date, time, weather, light, location, drone
   battery numbers, and the commit hash.
2. For each cell of the matrix, set the altitude, wait for the drone to hold
   steady, and start recording. Call out the clip number for the field sheet,
   then hover for 30 s.
3. Afterwards, copy the videos to `data/field/<date>/` (git-ignored, not
   committed) and run:
   ```powershell
   python infer/detect.py data/field/<date>/<clip>.mp4
   ```
4. Score the sampled frames into the results table below. Don't tune any
   thresholds against this data first. If thresholds change, score again on a
   separate session.

## 6. Results table (template)

Copy one table per session.

**Session:** ____ **Date:** ____ **Commit:** ____ **Weather / light:** ____

| Clip | Alt (m) | Gimbal | Pose | People (true) | Detected (solid) | Detected (incl. unknown) | False pos. / min | Mean count error | CHECK FIRST correct / wrong | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | 20 | −90° | Standing | | | | | | | |
| 02 | 20 | −90° | Walking | | | | | | | |
| 03 | 20 | −90° | Sitting | | | | | | | |
| 04 | 20 | −90° | Lying | | | | | | | |
| 05 | 20 | −90° | Partly hidden | | | | | | | |
| … | 40 | | | | | | | | | |
| … | 60 | | | | | | | | | |

| Hazard | Alt (m) | Boxed? | Class shown | Best confidence | Notes |
|---|---|---|---|---|---|
| Water (tarp) | | | | | |
| Rubble pile | | | | | |
| Fire (screen) | | | | | |

| No-drone baseline | People (true) | Counted | Missed | Time to find all (s) |
|---|---|---|---|---|
| Layout 1 | | | | |

### What to expect from bmett_v1

These numbers come from the dataset test, not the field:
- **People found at confidence 0.40:** about half on HERIDAL and about a third
  on VisDrone. So expect many missed people, especially at 60 m.
- **Water and rubble:** these will fail until they have training data.

Report misses honestly. They are the point of the test.
