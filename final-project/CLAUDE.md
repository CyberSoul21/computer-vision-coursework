# CVIS final project – session context

Context handed over between chat sessions (last update: 2026-12-22).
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
     s01_dataset.py ... s15_evaluation.py   one script per step (s09+ still empty)
     s04_essential_matrix_thread.py         parallel s04 (ProcessPoolExecutor, cfg.ESS_WORKERS), same outputs; used by main.py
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
- Initial pair is never hard-coded: always read from s04 (`i0` = world camera, `j0`).
- Old image is **never used to build the map** (steps 4–10); only localised in step 11.

## Pipeline and status

| Step | Content | Status |
|---|---|---|
| s01_dataset | calib (cv2.FileStorage), images; K_c, D_k_array, imageSize, imageList, dataset.png | ✅ |
| s02_matching | SuperPoint + LightGlue, all pairs, no filtering; `x<i>Data.txt`, `matches_<i>_<j>.txt` | ✅ |
| s03_unprojection | rays with Lab 5 `kannalaBrandtUnprojection`; round trip 6.4e-13 px | ✅ |
| s04_essential_matrix | E from rays (8-point) + Lab 3 `ransac` + angular residual, all new-new pairs; inliers -> graph (≥ MIN_PAIR_INLIERS); initial pair = most inliers with ≥ INIT_MIN_INLIERS and parallax ≥ INIT_MIN_PARALLAX_DEG; E of all pairs saved. **Old-new diagnostic removed** (was misleading, see findings) | ✅ |
| s05_feature_tracks | union-find (`fs.buildTracks`), inconsistent tracks dropped entirely; `tracks.txt` (nTracks x nImages, -1 = not seen) | ✅ |
| s06_relative_pose | `cvl.decomposeEssential` + ray cheirality (`fs.recoverPoseFromRays`, dot(X,v)>0); world = camera i0, baseline = 1; candidates.png | ✅ |
| s07_triangulation | Lab 5 `triangulateRaysPlanes` (two-view) on tracks seen by i0 and j0; filters: positive depth, residual < TRI_MAX_RESIDUAL_PX in both views, tri angle ≥ MIN_TRI_ANGLE_DEG; true KB pixel reprojection RMSE | ✅ |
| s08_bundle_adjustment | **two-view** fisheye BA (user's implementation): `fs.bundleAdjustmentFisheye` = Lab 4 (so(3) + `unitVectorFromAngles` unit baseline, camera i0 fixed) + Lab 5 KB residual, `least_squares(method='lm')` dense, no robust loss | ✅ reviewed |
| s09_pose_estimation | PnP **option B (user's choice)**: rays -> x/z, y/z -> `cv2.solvePnPRansac` with K=I, then own KB reprojection refinement | **next** |
| s10_incremental_sfm | register remaining new images (PnP -> triangulate -> BA), final global BA. Needs an **N-view BA** (partial visibility, 6 params per extra camera, sparse Jacobian `trf` + `jac_sparsity`, Huber) and N-view or best-pair triangulation; keep the two-view BA as a special case/check | |
| s11_localisation | old camera: 2D–3D via tracks -> PnP -> KB refinement; report world frame (camera i0, unit baseline) | |
| s12_common_regions | project shared 3D points old<->new, hull clipped to FOV + match-based baseline | |
| s13_colmap | COLMAP with OPENCV_FISHEYE, fixed intrinsics | |
| s14_vggt | VGGT results from Colab (undistorted inputs); store them in colab/ or data/, **never in results/** (clean.py deletes it) | |
| s15_evaluation | Sim(3) Umeyama alignment, rotation/position errors, ATE, CSV tables | |

### Current config.py values
s02: `SP_MAX_KEYPOINTS=2048, SP_DETECTION_THRESHOLD=1e-4, SP_RESIZE=1350, LG_FILTER_THRESHOLD=0.05`.
s04: `ESS_THRESHOLD_PX=2.0` (rad = px/fx), `ESS_RANSAC_P=0.999`, `ESS_MAX_ATTEMPTS=20000`,
`ESS_WORKERS=30`, `MIN_PAIR_INLIERS=30`, `INIT_MIN_INLIERS=100`, **`INIT_MIN_PARALLAX_DEG=4.0`**.
s05/s07: `MIN_TRACK_LENGTH=2`, `TRI_MAX_RESIDUAL_PX=2.0`, `MIN_TRI_ANGLE_DEG=1.5`.

## Current results (29 new images)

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
- Timing depends on the machine: s02 takes **19 s on berlin** (better GPU) vs ~1840 s on the local
  GTX 1050 Ti; s04 takes 71 s on berlin in parallel (ESS_WORKERS=30) vs ~1970 s sequential locally.
  Say which machine each time in the tables comes from.

## Key findings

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

## Next action

Explain s09_pose_estimation (register a third camera with PnP option B, then KB refinement),
no code until approved. In parallel (scratchpad): analyse old↔new matching for oldCol_1.
