# Perception for Autonomous Systems Study Book

[Functions and terms](reference.md) · [Course overview](../README.md) · [Reading the examples](#reading-the-examples)

Use **Ctrl+F** to find a method in the table. Open **Worked example** to jump to the application, or **Troubleshooting** to check why a result looks wrong. Each chapter links to the corresponding project notebook.

## Chapters

| Chapter | Search terms | Worked example | Troubleshooting |
|---|---|---|---|
| [01 · Image processing](01-basic-image-processing.md) | RGB, HSV, filters, thresholding, morphology, masks, contours | [Apples and green screen](01-basic-image-processing.md#weekly-project-01-apples-and-green-screen) | [Colour and masks](01-basic-image-processing.md#when-it-fails) |
| [02 · Image features](02-feature-detection.md) | Canny, Harris, Shi-Tomasi, SIFT, ORB, Hough, RANSAC, Lucas–Kanade, Farnebäck | [Robot tracking](02-feature-detection.md#weekly-project-02-robot-tracking) | [Matching and flow](02-feature-detection.md#when-it-fails) |
| [03 · Stereo vision](03-stereo-vision.md) | Epipolar lines, templates, SAD, SSD, NCC, disparity, depth | [Block matching](03-stereo-vision.md#weekly-project-03-block-matching-by-hand) | [Correspondences](03-stereo-vision.md#when-it-fails) |
| [04 · Camera calibration](04-calibration-and-epipolar.md) | Camera model, DLT, homography, distortion, essential and fundamental matrices, rectification | [Stereo calibration](04-calibration-and-epipolar.md#weekly-project-04-stereo-calibration) | [Calibration errors](04-calibration-and-epipolar.md#when-it-fails) |
| [05 · Point clouds](05-point-cloud-registration.md) | RGB-D, pose, normals, Kabsch, ICP, FPFH, RANSAC | [Registration](05-point-cloud-registration.md#weekly-project-05-registration-by-hand) | [Alignment](05-point-cloud-registration.md#when-it-fails) |
| [06 · Regression and clustering](06-regression-and-clustering.md) | Least squares, lidar ranging, k-means, mean shift, DBSCAN, silhouette | [K-means](06-regression-and-clustering.md#weekly-project-06-k-means-by-hand) | [Cluster quality](06-regression-and-clustering.md#when-it-fails) |
| [07 · State estimation](07-state-estimation.md) | Bayes, histogram, Kalman, EKF, UKF, particle filters | [Ball tracking](07-state-estimation.md#weekly-project-07-tracking-a-ball) | [Filter behaviour](07-state-estimation.md#when-it-fails) |
| [08 · Classification](08-classification.md) | PCA, k-NN, SVM, kernels, grid search, IoU, NMS | [Handwritten digits](08-classification.md#weekly-project-08-handwritten-digits) | [Prediction errors](08-classification.md#when-it-fails) |
| [09 · Visual odometry](09-visual-odometry.md) | Orientation, 3-D and 2-D pose, PnP, drift, bundle adjustment, VIO | [Stereo odometry](09-visual-odometry.md#weekly-project-09-stereo-visual-odometry) | [Motion estimates](09-visual-odometry.md#when-it-fails) |
| [Final project](final-project.md) | Husky, 3-D scene, detection, occlusion, validation without ground truth | [Tracking in 2-D and 3-D](final-project.md#tracking-in-2-d-and-3-d) | [Limits of the results](final-project.md#discussion-and-limitations) |

## Reading the examples

- **Sources.** Each chapter lists its lecture PDFs and exercises. These materials are distributed separately. **L2 s.12** means lecture 2, PDF page 12. **L4a** and **L4b** distinguish the two calibration lectures. **Cell 4.3** refers to the numbered heading in the original exercise.
- **Results.** Chapters 01–09 describe earlier exercise and project runs. Parameters, code, challenges and saved outputs can differ from the linked notebooks. The troubleshooting tables describe the worked examples. Review the inputs before comparing numerical results.
- **Images.** A grayscale array has shape `(h, w)` and a colour array `(h, w, 3)`. NumPy indexes `[y, x]`. OpenCV takes points as `(x, y)` and sizes as `(w, h)`. Convert `cv2.imread` colour output from BGR to RGB for Matplotlib. For standard OpenCV 8-bit HSV, hue runs from 0 to 179 and saturation and value from 0 to 255.
- **Figures.** Exercise plots illustrate recorded runs. Concept diagrams use sample images or synthetic inputs.

## Interpreting the results

The recorded checks for chapters 01–09 were mostly numerical, with interactive OpenCV and Open3D windows disabled. PLY checks used Open3D. A successful run alone cannot confirm visual correctness. Some formulas in the slides were images, so the notation here may differ.

- **Data-dependent settings.** Revisit colour limits, disparity range, detection thresholds and motion noise for new images or videos. Samples, random initialisation and RANSAC can change the results of registration and clustering.
- **Version differences.** The original exercises used `mutual_filter=True` and `create_mobius` with Open3D 0.19, `ndimage.convolve1d` with SciPy, and `tvec[0, 0]` to extract a scalar from a NumPy column vector.
- **Unresolved measurements.** Compare [map densities](05-point-cloud-registration.md#exercise-2-icp-and-reconstruction) using the same frame interval and voxel size. The [first 14 odometry frames](09-visual-odometry.md#weekly-project-09-stereo-visual-odometry) still show a discrepancy with the reference poses. The [Husky tests](final-project.md#tests-without-ground-truth) rely on a scale assumption and selected visual checks.

## Further reading

- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd edition, 2022.
- D. Forsyth and J. Ponce, *Computer Vision: A Modern Approach*, 2nd edition.
