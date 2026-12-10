# ToothFairy3 Interactive-Segmentation Evaluation

This is the source code for the evaluation of the submitted algorithms on the Grand-Challenge platform. The exact code for computing the Dice coefficient and the Hausdorff distance 95% can be found inside the evaluation.py file, under the `compute_dice()` and `compute_hd95()` functions. The Dice and Hausdorff distance are computed for each image-click pair and are then aggregated over 0-5 clicks using the Area Under the Curve (AUC) and the Final Dice / Final Hausdorff Distance to compute the final 4 metrics, as described [here](https://toothfairy3.grand-challenge.org/ranking-prizes/#task-2-iac-interactive-segmentation). 

If you find any problem in this code, please report it to us by opening an issue in this repository.

You can evaluate your algorithm locally by running `./test.sh` (or `test.ps1` on Windows) or the `run-pipeline.sh` in the parent directory.
Make sure to replace the hard-coded paths with the correct ones before running the scripts.

## Official ranking (ToothFairy3, MICCAI 2025)

- **Left and right IAC are ranked separately.** For each branch the script reports Dice and HD95 as the area under the click curve (`*_AUC`, trapezoidal rule over steps 0-5, so the maximum Dice AUC is 5) and after the last click (`*_Final`). The official ranking uses these 8 per-branch metrics plus the inference time (9 rankings, each weighted 1, averaged). The `Dice_AUC`, `HD95_AUC`, `Dice_Final` and `HD95_Final` columns are the averages over the two branches shown on the Grand Challenge leaderboard.
- **The AUC metrics and the inference time were computed offline.** The Grand Challenge test phase only ran the 5-click step, so its AUC columns are 0. After the challenge, all submitted containers were re-run by the organizers on a single server (same machine for every team, one container at a time) on all six click steps; the time is the total over the six steps of a case.
- **HD95 is computed in voxels** (`medpy` is called without voxel spacing). All volumes are resampled to 0.3 mm isotropic, so HD95 in mm = HD95 x 0.3.
- Before 2026-12 the committed `evaluation.py` contained duplicated lines from a bad merge and did not run, and it only reported the averaged metrics. Both issues are fixed.
