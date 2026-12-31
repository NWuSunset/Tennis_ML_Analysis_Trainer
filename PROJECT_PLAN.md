# Tennis vision project plan

Build a shared vision pipeline for fixed-camera singles footage. Use it to produce an offline movement review, and develop a simulated robot that intercepts incoming balls. Start with tracking, court calibration, and a small simulation. The simulation can establish how early and how accurately the robot needs a prediction while the vision work is underway.

## Starting point

The current entry point streams the video `data/yt_amateur_tennis.mp4` (video is relatively compressed, representing a semi worst case scenario for detection (though other impacts like weather conticitons could be factored)) through YOLO26 Nano and writes a video with person boxes and track IDs. 

Simple plan (may change): Starting with recorded, fixed-camera singles from behind the baseline and one short rally at a time (using downloaded videos). Treat the court landmarks and minimap in the reference screenshot as a target for the overlay. 

Using references from the already built tennis deep learning analyzer work by yastrebksv

## 1. Benchmark both players and map the court

1. Choosing two short segments from the existing footage, including a difficult far-player sequence. Use one for tuning and keep the other for evaluation. Mark both players' visibility and positions on sampled frames, with consecutive labels around dropouts to measure gaps.
2. Compare the current full-frame detector with the same detector on a padded, manually selected far-court crop. Include room beyond the baseline and sidelines. Map crop detections back into full-frame pixels. Compare raw detections with tracked outputs so you can tell whether the detector missed the player or the tracker lost the ID. The crop preserves more of the available detail through resizing, while source blur and compression still limit visibility. [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/)
3. Click at least four well-spread court-line intersections with known court coordinates and fit a homography. Check its error on additional intersections held out from the fit. Project each player's estimated ground contact using the bottom center of the box as a baseline. Mark estimates as uncertain when feet are hidden and suppress measurements through major gaps. Use the court plane for player positions and visible bounce estimates. An airborne ball pixel gives a viewing ray, leaving its height and depth ambiguous in a single frame. [OpenCV homography guide](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html) · [World Tennis court rules](https://www.world.tennis/en/about-us/governance/rules-and-regulations/)

**Automatic calibration experiment.** Compare the pretrained TennisCourtDetector against the manual calibration on frames from the amateur clay clip. The detector predicts named court landmarks, which you can match to the same court template. Fit both homographies using corresponding landmarks and score both against the same independently clicked intersections held out of each fit. Record failures when landmarks are obscured or out of frame. For a fixed view, reuse a validated homography until the camera moves or the view changes. [Kosolapov's tennis analysis article](https://medium.com/@kosolapov.aetp/tennis-analysis-using-deep-learning-and-machine-learning-a5a74db7e2ee) · [TennisCourtDetector repository](https://github.com/yastrebksv/TennisCourtDetector)

**Deliverable** — An annotated rally, a top-down court with player trails, and a baseline table showing visible-player recall by side, longest dropout, ID switches, false positives, and processing time. Keep the crop if it improves far-player coverage on the evaluation segment at an acceptable runtime cost.

## 2. Measure 2D ball tracking early

Start this once the player benchmark is running. Label ball centers and visibility frame by frame on a few short rallies. Include some frames where the ball is out of view so you can count false detections on those frames. Run a generic sports-ball detector as a baseline and compare it with the article's pretrained PyTorch implementation of TrackNet on the same clips. Score both in original frame coordinates. Keep complete clips separate for tuning and evaluation, then add footage from another session as it becomes available. TrackNet uses consecutive frames to help locate small, blurred balls. [TrackNet paper](https://arxiv.org/abs/1907.03698) · [TrackNet implementation and weights](https://github.com/yastrebksv/TrackNet)

**Deliverable** — A ball trail and a table with precision and recall at a stated pixel tolerance, median center error, and gap duration, including separate results for the far side. Record measured points, estimates, and missing observations explicitly. Use the failure cases to decide whether the next investment is better footage, better detection, or better tracking between detections.

**Offline bounce review.** Once ball tracks are usable, label a few bounce frames and try the reference project's CatBoost detector. Score bounce-event precision and recall with exact-frame and one-frame-tolerance matching. The detector uses trajectory samples after the candidate bounce, so any live use would carry a confirmation delay. The interception controller needs an estimate of where and when it can meet the ball before the capture window closes. [Bounce detection in the article](https://medium.com/@kosolapov.aetp/tennis-analysis-using-deep-learning-and-machine-learning-a5a74db7e2ee) · [TennisProject reference pipeline](https://github.com/yastrebksv/TennisProject)

## 3. Build a small interception simulator in parallel

Start in plain Python with a point-mass ball under gravity, a ground bounce, and a robot that moves in court X/Y with speed and acceleration limits. Put the center of the tennis-ball-sized capture sphere at a fixed height above the robot. Count a catch when the ball center enters that sphere, checking between simulation steps. Start with one scripted, reachable feed. Compare moving toward the ball's current X/Y with predicting where and when it will pass through capture height within the robot's working area. Give both controllers the same movement limits.

**Deliverable** — A repeatable set of simulated shots with hit rate, closest approach, target error, and lead time. Include unreachable shots and report them separately. Start with exact simulated observations, then inject measurement noise, dropped observations, and delay. This shows how much positioning error and observation age the controller can tolerate under the assumed robot limits. Advance to Isaac Sim when you want to test rendered cameras or model the robot chassis. [Isaac Sim camera sensors](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/sensors/isaacsim_sensors_camera.html)

## 4. Connect the shared pipeline to two outputs

- **Offline player review.** Produce a video with a synchronized court map and one review question the player can verify, such as how they recover toward their usual rally position after being pulled wide. Start with manually marked rally boundaries and show tracking gaps. Add near-player pose on selected clips when it answers a specific coaching question. Add live input after the recorded workflow is repeatable.
- **Vision-driven interception.** First feed the controller noisy simulated observations with known ground truth. Then use calibrated simulated camera views to evaluate recovery of court-space ball position and velocity. Synchronized calibrated views can triangulate 3D points. An exploratory single-view model can fit a constrained flight across several frames, with accuracy checked against simulated or independently measured ground truth. Judge the result by intercept error, time-to-intercept error, and hit rate under delay. [OpenCV camera calibration and 3D reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

Save structured observations alongside the overlay from the first milestone. Include the source frame and timestamp, pixel coordinates, court coordinates where available, confidence, and whether each value is observed, estimated, or missing. Offline review can smooth using later frames. Robot replay should deliver each observation at its simulated arrival time and use only information available by that point. Measure end-to-end observation age separately from detector runtime.

## First work session

Use `main.py` and `trackers/player_tracker.py` to compare full-frame YOLO26 with a padded far-court crop on the same labeled frames. Save the overlay and timestamped observations, then record far-player recall and longest gap. That result will tell you whether camera framing, person detection, or track continuity deserves the next iteration.
