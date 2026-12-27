# CVIS final project – session context

Context handed over between chat sessions (last update: 2026-12-22, s10 reviewed).
Read it fully before proposing anything.

## How we work (user's rules – mandatory)

- **Never edit, create or delete project files without the user's explicit approval.**
  First explain / show the draft (full code for review), then wait for "yes".
- We develop **step by step together**: for each step, first explain responsibility,
  operations and outputs; then show the draft; then write it after approval.
  The user sometimes implements/refactors a step themselves and asks for a review:
  then review the code + results, do not rewrite it.
- **The user runs the step scripts themselves** (VS Code F5 or `main.py`) and pastes the output.
  Explain how to run each step and what to check.
- Experiments / diagnostics go in the scratchpad (outside the project), never in `src/`.
- Stay **as close as possible to the lab work** (same style, same functions, txt files).
  Reuse functions from `cvLibrary.py` whenever possible; new functions go in `fisheyeSfM.py`
  and say which lab method they adapt.
- Code must be **self-contained** in `final-project/` (the code is uploaded to the professor):
  never import from `../labs`.
- **Keep code as simple as possible, lab style** (user's explicit request): easy to read and
  defend in the oral exam; plain loops, few helpers, no optional extras unless asked.

## Assignment (data/CVIS_Course_Assignment_2026_27.pdf)

Colonoscopy, same patient: **old image** from Seq_027, **new images** from Seq_035
(two weeks later). Same colonoscope, **Kannala-Brandt fisheye** calibration (`data/calib.yaml`,
fx 727.19, fy 728.60, cx 668.18, cy 503.40, k1..k4, 1350x1012, FOV ≈ 163°).

Goals:
1. **Localise the old camera** (describe world frame + pose). **Compulsory: use own SfM library.**
2. **Common regions** between old and new images (both directions).

Grading: slides+talk 10 %, quantitative tables (RMSE, time, matches) 10 %,
old camera localisation 40 % (method 10, performance 10, comparison vs COLMAP 10,
COLMAP with ≥10 new images 10), common regions 20 %, learned method
(DUSt3R / MASt3R / VGGT) 20 % (results 10, quantitative comparison 10).
Deliverable: ~10 slides, 15 min talk + 15 min questions on methods.

## Data (current)

- `data/old/oldCol_1.png` (the old image was changed several times: oldCol_5 -> oldCol_3 -> oldCol_1).
- `data/new/newCol_1..29.png` (**29 new images**; was 12 at the start).
- Image index: **0 = old image**, 1..29 = newCol_1..newCol_29 (numeric order).

## Environment

- Local machine: venv `/home/javier/venvs/computerVision/bin/python` (numpy 2.2.6, scipy, opencv 4.12,
  torch **2.8.0+cu126** so the GTX 1050 Ti (sm_61, 4 GB) works; `s02.selectDevice()` checks it;
  LightGlue editable install from `/home/javier/LightGlue`; kornia 0.8.2; COLMAP at `/usr/bin/colmap`).
- **berlin**: another machine the user runs the pipeline on (better GPU, many cores;
  commits "Tested on berlin", "Berlin results after thread implementation").
- VGGT-1B will not fit in 4 GB -> plan: run it on Colab (`colab/` folder) or on berlin.

## Project structure (final-project/)

```
data/        calib.yaml, old/oldCol_1.png, new/newCol_1..29.png, assignment PDF  (inputs, never written)
src/ config.py          paths (from Path(__file__)) + all parameters (grouped by step)
     cvLibrary.py       frozen copy of labs/cvLibrary.py (labs 1–5)
     plotUtils.py       lab plot helpers (drawRefSystem, ...) + ALL project figures (plotXxx per step, finish(show))
     tableUtils.py      saveTable (CSV for the slides)
     fisheyeSfM.py      new project functions (rays, tracks, pose, BA)
     s01_dataset.py ... s15_evaluation.py   one script per step (s01–s10 done, s11+ empty)
     s04_essential_matrix_thread.py         parallel s04 (ProcessPoolExecutor, cfg.ESS_WORKERS), same outputs; used by main.py
     s04b_view_graph.py                     loop-consistency filter of the s04 graph + initial pair (between s04 and s05)
main.py      runs the STEPS list in order: --from N, --to N (indices in STEPS), --clean [-y] (only from step 1);
             writes results/tables/main_times.csv
clean.py     deletes everything inside results/ (asks unless -y), recreates results/tables
results/sXX_*/ per-step outputs, results/tables/*.csv for slides
colab/, presentation/figures/ (empty), .gitignore, requirements.txt, README.md (empty)
```

Every step script: `run(show=False)` computes + saves + prints summary + figures;
`load()` (and lighter loaders like `loadKeypoints`, `loadInliers`, `loadPair`, `loadInitialPair`)
reads the saved output; `if __name__ == '__main__': run(show=True)`.
Scripts are run from `src/` (imports like `import config as cfg`, `import cvLibrary as cvl`).
Add each new step to `STEPS` in `main.py` once written.

### Conventions
- Save like the labs with `np.savetxt`: `K_c.txt`, `D_k_array.txt`, `T_w_c<i>.txt` (4x4),
  `x<i>Data.txt` (3xN homogeneous pixels), `v<i>.txt` (3xN rays), `X_w.txt` (4xN).
  Masks/images as PNG. Index lists as txt `%d`.
- `E_<i>_<j>.txt` is E_ji (v_j^T E v_i = 0), like Lab 2's E_21 with 1=i, 2=j.
- s04 `currentPairs()` reads `s04_essential.csv`: only files of the latest run are loaded (stale files ignored).
- **Map format** (s07 onwards): `X_w.txt` (4xM) + `trackIds.txt` (M,) = row of `tracks.txt` of each point.
  Observations of point m in camera k: `tracks[trackIds[m], k]` (if >= 0 and k registered).
- Initial pair is never hard-coded: always read from **s04b** `loadInitialPair()` (`i0` = world camera, `j0`).
  s05 builds tracks from `s04b.loadInliers()` (kept edges only); s06 still takes E/inliers from `s04.loadPair`.
- s09 `trackIds.txt` is the subset of map tracks **observed by camera k** (not the X_w column order of s07/s08);
  `inliers.txt` is a mask in that order. Beware when s10 loads it (rename suggested in review).
- Old image is **never used to build the map** (steps 4–10); only localised in step 11.

## Pipeline and status

| Step | Content | Status |
|---|---|---|
| s01_dataset | calib (cv2.FileStorage), images; K_c, D_k_array, imageSize, imageList, dataset.png | ✅ |
| s02_matching | SuperPoint + LightGlue, all pairs, no filtering; `x<i>Data.txt`, `matches_<i>_<j>.txt` | ✅ |
| s03_unprojection | rays with Lab 5 `kannalaBrandtUnprojection`; round trip 6.4e-13 px | ✅ |
| s04_essential_matrix | E from rays (8-point) + Lab 3 `ransac` + angular residual, all new-new pairs; inliers -> graph (≥ MIN_PAIR_INLIERS); initial pair = most inliers with ≥ INIT_MIN_INLIERS and parallax ≥ INIT_MIN_PARALLAX_DEG; E of all pairs saved. **Old-new diagnostic removed** (was misleading, see findings) | ✅ |
| s04b_view_graph | relative R of every edge (`fs.relativeRotations` = `recoverPoseFromRays`), rotation loop error of every triplet (`fs.tripletLoopErrors`, Lab 3 `rotationError`), keep edges in ≥ LOOP_MIN_TRIPLETS triplets with error < LOOP_MAX_DEG, largest component (`fs.filterViewGraph`); initial pair = s04 rule on kept edges with parallax ≥ LOOP_INIT_MIN_PARALLAX_DEG; `edges.txt`, `initPair.txt`, `s04b_triplets.csv`, `s04b_edges.csv`, loopErrors.png, keptEdges.png | ✅ run by the user (2026-12-22), identical to the scratchpad run |
| s05_feature_tracks | union-find (`fs.buildTracks`), inconsistent tracks dropped entirely; `tracks.txt` (nTracks x nImages, -1 = not seen) | ✅ |
| s06_relative_pose | `cvl.decomposeEssential` + ray cheirality (`fs.recoverPoseFromRays`, dot(X,v)>0); world = camera i0, baseline = 1; candidates.png | ✅ |
| s07_triangulation | Lab 5 `triangulateRaysPlanes` (two-view) on tracks seen by i0 and j0; filters: positive depth, residual < TRI_MAX_RESIDUAL_PX in both views, tri angle ≥ MIN_TRI_ANGLE_DEG; true KB pixel reprojection RMSE | ✅ |
| s08_bundle_adjustment | **two-view** fisheye BA (user's implementation): `fs.bundleAdjustmentFisheye` = Lab 4 (so(3) + `unitVectorFromAngles` unit baseline, camera i0 fixed) + Lab 5 KB residual, `least_squares(method='lm')` dense, no robust loss | ✅ reviewed |
| s09_pose_estimation | **user's implementation**: `fs.estimatePose` = Lab 3 `ransac` with 4-point EPnP (`fs.poseFromRays`: rays -> x/z, y/z, `cv2.solvePnP` EPNP, K=I, adapts Lab 4 perspectiveNPoint) + angular residual, then KB pixel refinement (`fs.refinePoseFisheye`, 6 params, lm) with inliers re-selected by KB error + positive depth (3 rounds); tries candidates by map-point count, first with ≥ PNP_MIN_INLIERS wins | ✅ reviewed (validated: re-registering j0 reproduces s08 pose to 0.007°) |
| s10_incremental_sfm | **user's implementation** (10A expand with s09 camera, 10B 3-camera BA, 10C loop: PnP by map-track count -> `expandMap` (tracks seen by k + another registered camera, `fs.triangulateNewPoints`) -> global BA `refineMap` (`fs.bundleAdjustmentFisheyeNViews`, trf + sparsity + x_scale='jac' + soft_l1 f_scale 1.0, max_nfev 200, positive-depth check) on a trial copy, accept on success; final rejection >= PNP_THRESHOLD_PX + final BA). Outputs: `beforeBA/`, `afterBA/`, final `T_w_c<k>`, `X_w`, `trackIds` (map format), `observations.txt`, `registeredCameras.txt`; tables s10_map_expansion, s10_bundle_adjustment, s10_registration, s10_reconstruction, s10_final_ba | ✅ reviewed by Claude 2026-12-22 (checklist passed, see 'Step 10 results') |
| s11_localisation | old camera: 2D–3D via tracks -> PnP -> KB refinement; report world frame (camera i0, unit baseline) | |
| s12_common_regions | project shared 3D points old<->new, hull clipped to FOV + match-based baseline | |
| s13_colmap | COLMAP with OPENCV_FISHEYE, fixed intrinsics | |
| s14_vggt | VGGT results from Colab (undistorted inputs); store them in colab/ or data/, **never in results/** (clean.py deletes it) | |
| s15_evaluation | Sim(3) Umeyama alignment, rotation/position errors, ATE, CSV tables | |

### Current config.py values
s02: `SP_MAX_KEYPOINTS=2048, SP_DETECTION_THRESHOLD=1e-4, SP_RESIZE=1350, LG_FILTER_THRESHOLD=0.05`.
s04: `ESS_THRESHOLD_PX=2.0` (rad = px/fx), `ESS_RANSAC_P=0.999`, `ESS_MAX_ATTEMPTS=20000`,
`ESS_WORKERS=30`, `MIN_PAIR_INLIERS=30`, `INIT_MIN_INLIERS=100`, `INIT_MIN_PARALLAX_DEG=4.0`
(now only used by s04's own choice, superseded by s04b).
s04b: `LOOP_MAX_DEG=1.0`, `LOOP_MIN_TRIPLETS=1`, **`LOOP_INIT_MIN_PARALLAX_DEG=1.5`**.
s05/s07: `MIN_TRACK_LENGTH=2`, `TRI_MAX_RESIDUAL_PX=2.0`, `MIN_TRI_ANGLE_DEG=1.5`.
s09: `PNP_THRESHOLD_PX=5.0` (differs from the 2 px of s04/s07; at 2 px too few inliers), `PNP_MIN_INLIERS=10`,
`PNP_MAX_ATTEMPTS=5000`.
s10 (Claude's draft only, not in config.py yet): `BA_LOSS_SCALE_PX=2.0` (soft_l1), `BA_MAX_ERR_PX=4.0`.

## Current results (29 new images)

**Current results/ (s04b–s09) come from the filtered graph** (user's run of `python main.py --from 5 --to 10`, local machine, 2026-12-22).
`results/s09_pose_estimation/T_w_c15.txt` is a stale file from the old run (cameraIdx.txt = 22); `clean.py` + full run removes it.
s09 RANSAC: 27/44 inliers in 51 attempts, 31 after KB re-selection.
- s04b: 397 triplets, median loop error 4.26°, 23 below 1°; **kept 45/142 edges, 17 images**
  (8, 9, 13–18, 20–28; dropped 1–7, 10–12, 19, 29); initial pair **newCol_20 – newCol_21**
  (219 inliers, parallax 1.58°).
- s05: 3402 tracks; s06: 215/219 in front, median tri angle 1.93° (weak depth);
  s07: 141/220 points, RMSE 0.749 px; s08: 0.749 -> 0.720 px.
- s09: newCol_22, 44 map observations -> 31 inliers at 5 px (stable over seeds, rotation spread 0.25°),
  RMSE 3.82 -> 2.78 px; at 2 px only 11–13 inliers (RMSE 0.97). Residuals attributed to weak map depth
  -> s10 joint BA should absorb them. Next candidates: 23 (35 map points), 24 (30), 26 (20), 9 (19).

### Step 10 results (user's s10, local run 2026-12-22; diagnostic scripts in scratchpad diag10*.py)
- Code checklist passed: packing `X_w[:3].T.flatten()` matches sparsity column `nPose + 3*point`; x_scale='jac';
  **two-view check: N-view BA linear loss on s06 poses + s07 map = 0.7203 px** (= s08; soft_l1 0.7237).
- Registered 22 -> 23 -> 24 -> 26 -> 25 -> 27 (same order as Claude's draft), then stops: 9 (8/28 PnP inliers),
  15 (6/18), 28 (5/14), 18 (6/12); 13, 14, 16, 17, 8 < 10 map matches. **8 cameras (20–27), 613 points,
  1411 observations, RMSE 1.050 px** (median 0.685, max 4.77). RMSE 0.72 (2 cams) -> 0.91 (3) -> ~1.06 (8).
  Final BA changes nothing (1.0498 -> 1.0494) since BA runs every iteration; 5 px rejection removed 1 obs.
- Anchors kept: camera 21 moves 0.03° from s08; camera 22 moves 0.33° / 0.077 baseline from s09.
- Vs pairwise E poses (19 edges among registered cams): rotation diff 0.3–2.5° (24–26: 3.75°),
  translation direction 3–22° (20–25: 37°) -> globally consistent (low-parallax E translation is noisy).
- Rotation vs cam 20 grows smoothly 3.0° (21) -> 15.9° (27). Centres z (baselines): 20: 0, 21: 0.95,
  22: 1.35, 23: 1.69, 24: 0.71, **25: −0.45**, 26: 3.45, 27: 4.07. **Camera 25 suspect**: behind cam 20,
  25->26 jump 4.4 baselines (vs ~0.4 for 21->22), worst RMSE 1.40 px, fewest obs (78), 37° vs E(20,25).
  Check before the COLMAP/s15 comparison; otherwise report as weak-depth limitation.
- Map: median distance 16 baselines from cam 20 (5–95 %: 10–21), median best tri angle 3.0° (p10 1.8°),
  **77 % of points seen by only 2 cameras** -> depth/scale along the optical axis is the weakest part.
- Track contamination confirmed: per camera 13–32 map tracks have a keypoint in k not used as observation;
  **0 of them reproject < 2 px** (wrong chained matches, not missed inliers).
- Fewer points than the draft (613 vs 889): `triangulateNewPoints` rejects the whole track if one view
  fails 2 px; 127 of 1081 untriangulated tracks would pass by dropping one observation (optional improvement).
- Open s10 review points (user decides): final rejection reuses PNP_THRESHOLD_PX (own BA threshold in config
  would be cleaner); `f_scale=1.0` hard-coded in fisheyeSfM; 10B `RuntimeError` (max_nfev) not caught;
  `main_times.csv` has no s10 row yet; stale `s06|s08/T_w_c8,9.txt`, `s09/T_w_c15.txt` (loaders ignore them).

Old (unfiltered graph, 8–9 map) results, kept for the slides' "before" column:

- s04: 406 new-new pairs, 140 graph edges, **one connected component** (all 29 images).
  Dense cluster 13–27 (consecutive frames, small parallax 0.5–1.5°); 8 and 9 bridge 1–11 with 13–27.
  Weak images (few edges / track observations): 29 (only edge to 28), 10, 11, 12, 4.
- Initial pair **newCol_8 – newCol_9** (198 inliers, parallax 5.5°). With INIT_MIN_PARALLAX_DEG=2
  it had flipped to 20–22 (206 inliers, 2.2°, median tri angle 2.7°, much worse map) after an s02 re-run
  -> threshold raised to 4°.
- s05: ~4400 tracks, max length 15; 6.9 % components inconsistent but they are **large**
  (biggest 597 nodes over 24 images, not on the border): dropping them loses ~1/3 of observations.
  Option B (split conflicting components) is the first improvement if s10 registration struggles.
- s06: candidate 0 with 200/200 votes, others 0; rotation 2.43°, camera 9 centre ≈ (−0.02, 0.02, −1):
  **backward motion along the optical axis (withdrawal)**; median tri angle 7.0°, residual 0.41 px.
  Far points near the epipole (image centre) have low tri angle; the fisheye periphery gives the good points.
- s07: 155 candidate tracks -> **125 map points** (1 behind, 21 residual, 8 angle), 77 seen in a 3rd image;
  reprojection median 0.43 px, **RMSE 0.68 px**, median tri angle 8.4°.
- s08: RMSE 0.6836 -> 0.6803 px (0.9 s). Tiny gain is expected (two views, triangulation already near
  optimal, residual dominated by integer-pixel SuperPoint keypoints). Translation elevation is 88.8°
  (near the azimuth/elevation pole, forward motion); tested a rotated basis: identical result, no change needed,
  but remember it if a BA misbehaves.
- s09 (user's implementation, 8–9 map): newCol_14 failed (6 inliers), **newCol_15 registered with
  10/21 inliers at 5 px** (7 at 2 px), RMSE 2.99 -> 2.31 px, rotation 8.75° vs camera 8, centre
  (0.13, 0.05, −0.79). Above chance (shuffled 2D–3D: 0 or 4 = minimal sample) but 2 of 8 seeds give
  another pose (7 inliers), and it disagrees with E(8,15)/E(9,15) by 3.3°/3.8° in rotation.
- Timing depends on the machine: s02 takes **19 s on berlin** (better GPU) vs ~1840 s on the local
  GTX 1050 Ti; s04 takes 71 s on berlin in parallel (ESS_WORKERS=30) vs ~1970 s sequential locally.
  Say which machine each time in the tables comes from.

## Key findings

- **Two rigid blocks (found while drafting s10, 2026-12-22):** after the loop filter, 13–17 and 20–27 are each
  internally consistent but cannot be joined (PnP across the gap finds ~7 consistent points). Rigid SfM only
  works locally (tissue deformation over time) -> choose the block the old image overlaps (see Next action).
- **The pairwise geometry is globally inconsistent (found while doing s09, 2026-12-22).**
  Rotation loop error R_bc R_ab vs R_ac over all 397 triplets: median **4.3°** (should be < 1°).
  Not the estimator (5-point + MAGSAC gives median 3.7°), not low parallax (error does not shrink
  with parallax), not specular highlights (no saturated inlier keypoints). Most likely tissue
  deformation between non-adjacent frames + outlier-heavy matches (inlier ratio 20–28 %).
  Consequences: chained track matches are often wrong (of newCol_14's 21 track 2D–3D matches only
  9 were direct 8–14 inliers; the rest violated the 8–14 epipolar constraint by 0.2–5°), and PnP from
  the 8–9 map could not find a consistent pose. Fix: **s04b loop-consistency filter**.
  Only 23 triplets close below 1°; densest consistent block **13–17** (all its triplets < 1°),
  which is also where the old image (oldCol_3) matched (15, 16). If s10 runs out of cameras,
  try LOOP_MAX_DEG 1.5–2°.
- **Old↔new matching is the main risk.** With oldCol_5 every matcher tested (SuperPoint/LightGlue
  variants, ALIKED, LoFTR) was at chance level. With oldCol_3 + 29 new images only old–newCol_16
  (18 raw RANSAC votes vs 5–7 shuffled, stable over seeds) and maybe old–15 (13–14 vs 5–6) were above
  chance: far too few for PnP. Note: "8 inliers" is the free minimal sample of the 8-point method.
  The current old image oldCol_1 has **not been analysed yet**.
- The s04 old-new diagnostic was removed because `ransacEssentialRays` returns 0 below 8 inliers,
  which made every shuffled run 0 and flagged any real pair with ≥ 8 as "above chance".
  Raw votes can be checked in the scratchpad if needed for a slide.
- Ideas not yet tried for old-new: rotation sweep (rotate in code about the principal point,
  map keypoints back), CLAHE contrast, MASt3R matching (also counts for the learned-method grade).
- RANSAC: most pairs hit ESS_MAX_ATTEMPTS (inlier ratio < 40 % -> 8-point needs > 20000 attempts).
- Keypoints on the black octagon border were discussed (FOV filter before LightGlue); not applied.
- SuperPoint at SP_RESIZE=1350 gives integer-pixel keypoints (±0.5 px quantisation).

## Step 10 reference (Claude's draft, tested in the scratchpad on 2026-12-22, NOT in the project)

Files: `/tmp/claude-1000/s/774128911440/scratchpad/s10/src/` (`s10_incremental_sfm.py`,
`fisheyeSfM.py` section "N-view triangulation and bundle adjustment", `plotUtils.py` plotSfMMap /
plotSfMIterations) and `/tmp/claude-1000/s/774128911440/scratchpad/s10_fs.py`. The scratchpad may be
wiped: use it only to compare with the user's s10, never copy it over the user's code.
Approved design (user said yes to all 3): BA every iteration (global, so it is also the final BA),
N-view planes triangulation (Lab 5 extended: 2 planes per ray, SVD of 2n x 4), robust loss.

Lessons to check when reviewing the user's s10 BA:
- **Sparsity vs packing**: Lab 4 packs points as `X[:3].flatten()` = all X, then all Y, then all Z.
  The Jacobian sparsity must then use columns `ptStart + m`, `ptStart + nPoints + m`,
  `ptStart + 2*nPoints + m`, NOT `ptStart + 3m .. 3m+2`. Wrong pattern -> silent bad result
  (two-view check gave 0.744 instead of 0.720 px).
- **`x_scale='jac'` is needed** with `trf` + `jac_sparsity` (lsmr solver): without it 1874 evaluations
  even for two views; with it 11 evaluations, identical result.
- **Huber stalls** with `trf` + sparse (3000 evaluations, no convergence); `soft_l1` (smooth Huber,
  f_scale 2 px) converges in ~28 evaluations to almost the same RMSE (0.905 vs 0.902 linear).
  Only ~2 of 508 observations were > 4 px, so the loss choice matters little.
- **Two-view check**: N-view BA with cameras i0, j0, s06 poses + s07 map, no robust loss, must give
  the s08 RMSE (**0.7203 px** for pair 20–21).
- Rejected observations: set to -1 in a copy of tracks (map format unchanged); a removed point gets
  its whole track row set to -1 so it is never re-triangulated.

Draft results (pair 20–21 map): 22 (31 PnP inliers) -> 23 -> 24 -> 26 -> 25 -> 27, then stops;
**8 cameras (20–27), 889 points, 1993 observations, RMSE 1.019 px**, loop 11 s (local).
Each iteration: RMSE ~1.07–1.16 before BA -> 0.90–1.06 after, 0–3 observations removed.
Not registered: 8, 9, 13–18, 28 (e.g. newCol_15 sees 24 map points but PnP agrees on only 7).
Test with initial pair forced to **13–16**: 13–17 reconstruct (5 cameras, 268 points, 0.985 px), then stop.

## Next action

1. s10 done and reviewed (see 'Step 10 results'); open points there are the user's choice.
2. **Decision pending: which consistent block to reconstruct.** The kept graph has two rigid blocks,
   **13–17** and **20–27**, joined only by weak edges (14–25, 15–20, 15–25); SfM cannot cross the gap in
   either direction. The block must be the one the old image overlaps -> first analyse old↔new matching
   for **oldCol_1** (scratchpad; raw RANSAC votes vs shuffled, as done for oldCol_3) against the 17 kept
   images. If 20–27: keep the current initial pair (8 cameras, better for COLMAP ≥ 10 images). If 13–17:
   add a config option so s04b restricts the initial pair to that block (never hard-code it in scripts).
3. Open s09 review points (user decides, do not edit): loop may end unconverged after 3 rounds;
   "before" is the 4-point RANSAC EPnP pose; s09 `trackIds.txt` name clash with the map format;
   table lacks time_s, RANSAC votes and failed candidates; PNP_THRESHOLD_PX=5 vs 2 px elsewhere.
4. Uncommitted work in the tree: s04b + downstream edits, the s04b→s09 results, the user's s10A and
   N-view functions (user commits when ready).
