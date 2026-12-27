# Final project - Tracking the Husky A200

[Course overview](../README.md) | [Project description (PDF)](Final%20Project%20-%20Description.pdf) | [Study book analysis](../study-book/final-project.md) | [Tracking video](results/husky_tracking.mp4)

The project uses a fixed stereo camera to locate a Husky A200 in 2D and 3D and estimate its trajectory while an obstacle hides it.

## Data

Download the five archives from **DTU Learn**. Extract each one into its matching folder below. The repository keeps the directory structure with `.gitkeep` files. The raw images stay local.

| Archive | Left frames | Right frames | Pairs |
|---|---|---|---:|
| `0_calib.zip` | [0_calib/left](0_calib/left/) | [0_calib/right](0_calib/right/) | 37 |
| `1_no_obstacle.zip` | [1_no_obstacle/left](1_no_obstacle/left/) | [1_no_obstacle/right](1_no_obstacle/right/) | 256 |
| `2_obstacle.zip` | [2_obstacle/left](2_obstacle/left/) | [2_obstacle/right](2_obstacle/right/) | 291 |
| `3_curved_bend.zip` | [3_curved_bend/left](3_curved_bend/left/) | [3_curved_bend/right](3_curved_bend/right/) | 397 |
| `4_circle.zip` | [4_circle/left](4_circle/left/) | [4_circle/right](4_circle/right/) | 650 |

Both notebooks read images directly from each sequence folder, for example `0_calib/left/*.png` and `0_calib/right/*.png`.

## Run order

Use a Jupyter kernel with OpenCV (`cv2`), NumPy, Matplotlib, imutils and scikit-learn. Start each notebook in `final-project/` and run its cells from top to bottom.

1. **[Tracking notebook](final-project.ipynb)** calibrates and rectifies the stereo pair, detects the robot and tracks it through occlusion. The checkerboard has 7 by 5 inner corners. The notebook uses the instructor's square size of **0.080 m** to set the scale. Set `MAKE_VIDEO = False` in the last section to skip video generation.
2. **[Approach tests](final-project-approach-tests.ipynb)** loads the saved calibration, backgrounds and detections to compare methods. The main detector supplies the reference boxes. The project has no ground-truth robot trajectory.

## Saved results

The [results folder](results/) contains calibration files, background images, detections, CSV tracks, PLY point clouds and the video. The notebooks reuse saved intermediates. Before changing the input data or calibration settings, move the existing `results/` folder to a backup location and rerun the tracking notebook first.
