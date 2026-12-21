# CVIS final project – session context

Context handed over from a previous chat session (last update: 2026-12-21).
Read it fully before proposing anything.

## How we work (user's rules – mandatory)

- **Never edit, create or delete project files without the user's explicit approval.**
  First explain / show the draft (full code for review), then wait for "yes".
- We develop **step by step together**: for each step, first explain responsibility,
  operations and outputs; then show the draft; then write it after approval.
- **The user runs the step scripts themselves** (VS Code F5 "Python: Current File" or terminal)
  and pastes the terminal output. Explain how to run each step and what to check.
- Experiments / diagnostics go in the scratchpad (outside the project), never in `src/`.
- Stay **as close as possible to the lab work** (same style, same functions, txt files).
  Reuse functions from `cvLibrary.py` whenever possible; new functions go in `fisheyeSfM.py`
  and say which lab method they adapt.
- Code must be **self-contained** in `final-project/` (the code is uploaded to the professor):
  never import from `../labs`.

## Assignment (data/CVIS_Course_Assignment_2026_27.pdf)

Colonoscopy, same patient: **old image** from Seq_027, **12 new images** from Seq_035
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

## Environment

- venv: `/home/javier/venvs/computerVision/bin/python` (numpy 2.2.6, scipy, opencv 4.12,
  torch **2.8.0+cu126** – reinstalled from cu128 so the GTX 1050 Ti (sm_61, 4 GB) works;
  LightGlue editable install from `/home/javier/LightGlue`; kornia 0.8.2; COLMAP at `/usr/bin/colmap`).
- VGGT-1B will not fit in 4 GB -> plan: run it on Colab (`colab/` folder).

## Project structure (final-project/)

```
data/ calib.yaml, old/oldCol_3.png, new/newCol_1..12.png, assignment PDF   (inputs, never written)
src/  config.py          paths (from Path(__file__)) + all parameters
      cvLibrary.py       frozen copy of labs/cvLibrary.py (labs 1–5)
      plotUtils.py       copy of labs/lab04/plotGroundTruth.py (drawRefSystem, ...)
      fisheyeSfM.py      new project functions (rays)
      s01_dataset.py ... s15_evaluation.py   one script per step
main.py (empty, will call s01.run() ... s15.run())
results/sXX_*/ per-step outputs, results/tables/*.csv for slides
colab/, presentation/figures/, .gitignore, requirements.txt (torch +cu126 index), README.md (empty)
```

Every step script: `run(show=False)` computes + saves + prints summary + figures;
`load()` reads the saved output for later steps; `if __name__ == '__main__': run(show=True)`.
Scripts are run from `src/` (imports like `import config as cfg`, `import cvLibrary as cvl`).

### Conventions
- Image index: **0 = old image**, 1..12 = newCol_1..newCol_12 (numeric order).
- Save like the labs with `np.savetxt`: `K_c.txt`, `D_k_array.txt`, `T_w_c<i>.txt` (4x4),
  `x<i>Data.txt` (3xN homogeneous pixels), `v<i>.txt` (3xN rays), `X_w.txt` (4xN).
  Masks/images as PNG. Index lists as txt `%d`.
- `E_<i>_<j>.txt` is E_ji (v_j^T E v_i = 0), like Lab 2's E_21 with 1=i, 2=j.
- Old image is **never used to build the map** (steps 4–10); only localised in step 11.

## Pipeline (agreed) and status

| Step | Content | Status |
|---|---|---|
| s01_dataset | load calib (cv2.FileStorage), images; save K_c, D_k_array, imageSize, imageList, dataset.png | ✅ done & run (masks were removed on purpose: keep it like the labs) |
| s02_matching | SuperPoint + LightGlue, all 78 pairs, no filtering; keypoints `x<i>Data.txt`, `matches_<i>_<j>.txt` (idx_i idx_j score) | ✅ done & run |
| s03_unprojection | rays with Lab 5 `kannalaBrandtUnprojection`; round-trip check; rayAngles.png, rays3D.png | ✅ done & run: round trip 6.4e-13 px, 37.5 % rays > 45°, θmax 86.2° |
| s04_essential_matrix | E from rays (8-point) + Lab 3 `ransac` + angular residual, all 66 new-new pairs; inliers -> graph; initial pair = most inliers with ≥100 inliers and parallax ≥2°; **option B: save E of all pairs**; old-new diagnostic vs chance level (shuffled matches) in `old/` | ✅ **written, synthetic test passed, NOT yet run by the user** |
| s05_feature_tracks | union of verified inliers into tracks | next |
| s06_relative_pose | initial pair: `decomposeEssential` + ray cheirality (dot(X,v)>0) | |
| s07_triangulation | `triangulateRaysPlanes` (Lab 5) | |
| s08_bundle_adjustment | N-view fisheye BA (Lab 4 N-view + Lab 5 KB residual), sparse Jacobian, robust loss, gauge fix | |
| s09_pose_estimation | PnP **option B (user's choice)**: rays -> x/z, y/z -> `cv2.solvePnPRansac` with K=I, then own KB reprojection refinement | |
| s10_incremental_sfm | register remaining new images (PnP -> triangulate -> BA), final global BA | |
| s11_localisation | old camera: 2D–3D via tracks -> PnP -> KB refinement; define world frame (camera 1 of init pair, unit baseline) | |
| s12_common_regions | project shared 3D points old<->new, hull clipped to FOV + match-based baseline | |
| s13_colmap | COLMAP with OPENCV_FISHEYE, fixed intrinsics, 13 images | |
| s14_vggt | load VGGT results from Colab (undistorted inputs) | |
| s15_evaluation | Sim(3) Umeyama alignment, rotation/position errors, ATE, CSV tables | |

### Current config.py values set by the user (step 2)
`SP_MAX_KEYPOINTS=2048, SP_DETECTION_THRESHOLD=1e-4, SP_RESIZE=1350, LG_FILTER_THRESHOLD=0.05`.
Step 4: `ESS_THRESHOLD_PX=2.0` (-> rad = px/fx), `MIN_PAIR_INLIERS=30`, `INIT_MIN_INLIERS=100`,
`INIT_MIN_PARALLAX_DEG=2.0`, `N_SHUFFLES=10`.

### fisheyeSfM.py functions so far
`essentialFromRays` (Lab 2 8-point on rays, no Hartley, returns None if degenerate),
`essentialResidualsRays` (mean of the two angles to the epipolar planes, rad),
`ransacEssentialRays` (cvl.ransac + LS refit kept only if it does not lose inliers),
`rotationFromRays` (Kabsch), `parallaxAngles`, `epipolarCurve` (KB projection of the epipolar plane).
Synthetic test (scratchpad): exact E at 84°, RANSAC with 30 % outliers -> rotation error 0.09°.

## Key findings so far

- **Old↔new matching is the main risk.** With the original old image (oldCol_5), every matcher
  tested (SuperPoint/LightGlue variants, ALIKED, LoFTR) gave old-new E-RANSAC inliers at
  **chance level** (shuffled-match test). LightGlue without early stopping found 0 matches.
  Rotating the old image 180° (done by editing the file – rejected: breaks K, principal point
  is not the image centre, colours changed) did not help.
  The **user then replaced the old image with `oldCol_3.png` on purpose** and re-ran s01–s03.
  Step 4's diagnostic will tell whether oldCol_3 has above-chance inliers.
- Ideas not yet tried for old-new: rotation sweep (rotate in code about the principal point,
  map keypoints back), CLAHE contrast, MASt3R matching.
- New-new matching is fine; full resolution + lower threshold gave 3–5x more verified inliers.
- `newCol_12` is very different (dark, close-up): likely not registered.
- Keypoints appear on the black octagon border (θ up to 86° > 81° FOV): a FOV/specular
  keypoint filter (drop keypoints *before* LightGlue) was discussed; user chose to stay
  lab-like (no filter) for now; revisit if RANSAC suffers.
- SuperPoint at SP_RESIZE=1350 gives integer-pixel keypoints (±0.5 px quantisation).

## Next action

User runs `s04_essential_matrix.py` and pastes the output. Then review: initial pair, inlier
matrix, epipolar curves, old-new diagnostic. Then explain s05_feature_tracks (no code until approved).
