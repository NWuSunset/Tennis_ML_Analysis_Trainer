# Tennis vision project plan

Build a shared vision pipeline for fixed-camera singles footage. Use it to produce an offline movement review, and develop a simulated robot that intercepts incoming balls. Start with tracking, court calibration, and a small simulation. The simulation can establish how early and how accurately the robot needs a prediction while the vision work is underway.

## Starting point

The current entry point streams the video `data/yt_amateur_tennis.mp4` (video is relatively compressed, representing a semi worst case scenario for detection (though other impacts like weather conticitons could be factored)) through YOLO26 Nano and writes a video with person boxes and track IDs. 

Simple plan (may change): Starting with recorded, fixed-camera singles from behind the baseline and one short rally at a time (using downloaded videos). Treat the court landmarks and minimap in the reference screenshot as a target for the overlay. 

Using references from the already built tennis deep learning analyzer work by yastrebksv


** Implement code for generating a court homography given existing manually selected video points. Which then needs to be upgraded to automatically detected court points (likely with ML model)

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

## 3. Build and test the interception simulator

**First scenario.** A scripted opponent on the far side feeds a ball across the net. A robot on the near side moves in court X/Y and attempts one catch after the first bounce. Its capture sphere is mounted at a fixed height above the base. Start with a fixed camera behind the near baseline, matching the video used for player tracking. Use metres and seconds in the simulator, with the far-left singles corner as the origin and Z pointing up.

### 3.1 Establish what the robot can reach

Build a small Python simulation with gravity, a ground bounce, the robot's starting pose, speed and acceleration limits, and a bounded driving area. Treat the capture sphere as a scoring volume. A catch occurs when the ball centre enters it during the allowed window. Check between simulation ticks so fast crossings still count. Start with one repeatable feed, then add easy catches, late launches, wide balls, and shots outside the robot's reach.

Compare a stationary robot, a robot that chases the ball's current X/Y, and a robot that predicts a future intercept. For the predictive controller, extrapolate the observed ball position and velocity with a simple gravity and bounce model, find candidate times at capture height, and select a position it can reach in time. Use the same robot limits and shots for all three. Check the perfect-state run first so missed catches can be attributed to motion or prediction before adding perception.

**Pass condition** — The robot collects the easy feed repeatedly, fails the deliberately unreachable case, and reports catch rate on the reachable set, closest approach, and the time available to move.

### 3.2 Test estimates before rendering cameras

Replay the same shots through an observation interface. Start with exact simulated measurements, then add timestamped position noise, missed frames, and delivery delay. The controller gets only observations that have arrived by its current tick. Keep simulator ground truth available to the scorer so it can measure the position and timing errors of predicted intercepts. Start with a simple velocity or ballistic fit and update the prediction as measurements arrive. Include a response for stale observations or a shot the robot cannot reach.

**Pass condition** — Produce a table of catch rate and median and 95th-percentile intercept error across several delay and noise settings. Use it to set the camera and detection accuracy goals for the next step.

### 3.3 Add rendered observations in Isaac Sim

Create a metric court with painted lines, a net, a ball, a scripted moving opponent, and a simple robot proxy. Reproduce the Python shot scenarios before adding a detailed chassis. Give physics, cameras, and control explicit update rates, and record capture and delivery times. Save the camera calibration and simulator truth for each run. Use physics substeps or continuous collision detection where appropriate, and check that the recorded ball path and bounce agree with the intended scenario. [Isaac Sim camera sensors](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/sensors/isaacsim_sensors_camera.html) · [Isaac Sim physics fundamentals](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/physics/simulation_fundamentals.html)

1. **Court landmarks.** Run the existing court model on a full rendered frame. Match detected landmarks to the court template and fit a ground-plane homography. Compare against manual clicks on real footage and known projected landmarks in simulation. Check held-out line intersections before reusing a fixed camera's calibration. Use the resulting map to place the padded player crops and locate the net on the court surface.
2. **Opponent movement.** Reuse the two-crop YOLO detector and map the opponent's estimated foot position into court X/Y. Estimate velocity from a short history and compare both position and velocity against simulated truth. Use the opponent's position for an initial ready position or as a cue for where a shot may originate. The first interception controller can run from ball observations and robot pose alone.
3. **Ball flight.** Run the ball detector on timestamped frames. Benchmark its 2D observations on one camera. For the first camera-driven 3D test, add a synchronized oblique camera and triangulate paired observations with the calibrated camera models. Use the simulator's camera calibration initially to isolate ball-tracking error. A single-view flight fit is another experiment if one camera is a design goal. The court homography supplies ground-plane positions for players and estimated bounce contacts. Recovering the ball in flight takes depth information or a constrained trajectory model. [OpenCV camera calibration and 3D reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
4. **Robot position.** Feed the controller a simulated robot pose first, then test pose updates from an overhead marker or simulated odometry. Log robot pose and commands alongside detections so a failed catch can be traced back to perception, prediction, or motion.

**Pass condition** — Run the same shot suite with simulated state and with the rendered-camera pipeline. Report court landmark error, opponent position error, 3D ball and intercept error, observation age, and catch rate. Log any simulator-provided calibration or robot pose used during the run.

### 3.4 Train on the failures you can measure

Start with pretrained models and the physics-based controller. Vary ball speed and landing position, opponent motion, camera pose, lighting, surface colour, and occlusions on seeded runs. If ball or court detection is the limiting factor, generate labelled image sequences for that specific model with Replicator and test improvements on held-out simulated clips and the original amateur footage. Keep complete rallies or camera setups together when making splits. Consider training a control policy after the same benchmark shows a repeatable limit in the physics-based controller. [Isaac Sim synthetic data and evaluation](https://docs.isaacsim.omniverse.nvidia.com/latest/introduction/reference_architecture.html)

## 4. Connect the shared pipeline to two outputs

- **Offline player review.** Produce a video with a synchronized court map and one review question the player can verify, such as how they recover toward their usual rally position after being pulled wide. Start with manually marked rally boundaries and show tracking gaps. Add near-player pose on selected clips when it answers a specific coaching question. Add live input after the recorded workflow is repeatable.
- **Vision-driven interception.** Use the simulator benchmark to test the same court, player, and ball observations that feed the offline tool. Run the control loop using only observations available at the time of each decision.

Save structured observations alongside the overlay from the first milestone. Include the source frame and timestamp, pixel coordinates, court coordinates where available, confidence, and whether each value is observed, estimated, or missing. Offline review can smooth using later frames. Robot replay should deliver each observation at its simulated arrival time and use only information available by that point. Measure end-to-end observation age separately from detector runtime.

## Next work session

Build one repeatable Python shot with one bounce and a speed-limited robot. Record the ball and robot positions at every tick, then plot both paths from above and mark the predicted intercept and closest approach. Use the current amateur clip in parallel to check the manual homography and player minimap. These two results give you a control baseline and a camera geometry baseline before combining them in Isaac Sim.
