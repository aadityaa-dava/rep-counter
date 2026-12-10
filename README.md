# RepCounter

Counts **push-ups, squats and bicep curls** from an uploaded video or a live USB webcam, running fully on an **NVIDIA Jetson Orin Nano**. It also checks how deep each rep goes, so partial reps are not counted as full ones.

| Push-ups | Squats | Bicep curls |
|:---:|:---:|:---:|
| ![push-ups](docs/demo_pushup.gif) | ![squats](docs/demo_squat.gif) | ![curls](docs/demo_curl.gif) |

**Presentation:** [slides (PDF)](docs/RepCounter_Presentation.pdf) · [slides with animations and speaker notes (PowerPoint)](docs/RepCounter_Presentation.pptx)

## What it does

- **Two ways to use it:** upload a video, or stand in front of a webcam, do your set, and press Stop to get the full report.
- **Every rep is measured:** start time, end time, duration, deepest and highest joint angle, and whether it was a full or partial rep.
- **Outputs:** an annotated video, a CSV with one row per rep, a joint-angle plot, and a summary (total reps, partial reps, average seconds per rep, FPS).
- **Runs on the device:** no cloud, no internet needed once the model is exported.

## How it works

![pipeline](docs/pipeline.png)

1. **Pose:** YOLOv8n-pose finds 17 body keypoints in every frame. The model is exported to a **TensorRT FP16** engine for speed on the Jetson.
2. **Tracking:** ByteTrack keeps the same person across frames. If several people are visible, the largest one is used.
3. **Angle:** the elbow angle (shoulder, elbow, wrist) is used for push-ups and curls, the knee angle (hip, knee, ankle) for squats. The side with the more confident keypoints is used, and the angle is smoothed over 5 frames.
4. **Counting:** a state machine with **two thresholds** (one for each direction), so jitter near a threshold cannot count a rep twice.
   - A rep **starts** when the angle drops below the start threshold and **ends** when it rises above the end threshold.
   - It is a **full** rep if the lowest angle reached the depth target, and **partial** if it stayed above the drop limit.

| Exercise | Joint | Rep starts below | Rep ends above | Full rep if lowest angle below | Partial if lowest angle above |
|---|---|---|---|---|---|
| Push-up | elbow | 130° | 150° | 100° | 120° |
| Squat | knee | 150° | 160° | 100° | 140° |
| Bicep curl | elbow | 120° | 135° | 70° | 100° |

Joint angle over time for one clip of each exercise (shaded areas are counted reps, numbered):

![push-up angles](docs/angles_pushup.png)
![squat angles](docs/angles_squat.png)
![curl angles](docs/angles_curl.png)

## Results

Evaluated on short clips from the internet, counted by hand. Thresholds were tuned on 6 clips, and 2 clips were held out for testing (see the `split` column). A clip is correct only when the count matches exactly.

<!-- RESULTS_START -->

| clip | exercise | split | truth | pred | error | fps |
|---|---|---|---|---|---|---|
| pushup1 | pushup | tune | 2 | 2 | 0 | 7.9 |
| pushup2 | pushup | tune | 1 | 1 | 0 | 9.4 |
| pushup3 | pushup | heldout | 11 | 11 | 0 | 14.8 |
| squat1 | squat | tune | 8 | 8 | 0 | 20.9 |
| squat2 | squat | tune | 3 | 3 | 0 | 18.7 |
| squat3 | squat | tune | 4 | 4 | 0 | 14.0 |
| bicepcurl1 | curl | tune | 3 | 3 | 0 | 13.8 |
| bicepcurl2 | curl | heldout | 3 | 3 | 0 | 12.4 |

<!-- RESULTS_END -->

All 8 clips were counted exactly, including both held-out clips. The test set is small, so more clips are needed for a stronger claim.

Speed on the Jetson Orin Nano: about 6 to 7 FPS with the plain PyTorch model, and about **8 to 21 FPS** with the TensorRT engine (evaluation runs, no video saving). With video saving, a threaded writer keeps it at about 14 FPS on `pushup1`.

## Dashboard

A Streamlit dashboard runs on the Jetson. Pick an exercise, choose a sample clip, upload a video or start the live camera, and review the result.

![dashboard home](docs/dashboard_home.png)
![push-up result](docs/dashboard_pushup.png)
![curl result](docs/dashboard_curl.png)

## Live camera mode

Count reps in real time from a USB webcam, with no video file needed.

1. In the dashboard sidebar, pick the exercise and choose **Live camera**.
2. Press **Start camera** and wait 2 to 3 seconds (the camera adjusts its exposure first).
3. Do your set. The page updates about twice a second with the live annotated frame, a pulsing **LIVE** badge, the **reps so far**, the current **joint angle**, the **phase** (UP or DOWN) and the **FPS**.
4. Press **Stop and show results**. The recording is saved and you get the same report as for a video: total, full and partial reps, rep-by-rep bubbles, the recorded annotated video, the angle plot and the rep table with CSV download.

How it works:
- `backend/live_counter.py` opens the camera with OpenCV (V4L2, MJPG, 640x480) and runs the same pose, tracking, angle and counting code as for videos, using wall-clock time.
- While it runs, it writes the latest frame to `results/live_frame.jpg` and the running numbers to `results/live_status.json`, which the dashboard reads.
- The dashboard stops it by creating the file `results/live_stop`. The recording is then re-timed with ffmpeg so it plays at real speed.
- Outputs: `results/live_annotated.mp4`, `results/live_reps.csv` and `results/live_angles.csv`. Each new live run replaces the previous one, so copy these files elsewhere to keep them.

In testing on the Jetson, live mode ran at about 20 FPS. Live counting uses the same thresholds as the video evaluation, but its accuracy has not been evaluated separately.

Camera tips: film from the side for push-ups and squats, keep your whole body in view, and use good lighting.

## Run it

The project runs inside the Ultralytics Jetson container.

```bash
# 1. start the container (USB webcam on /dev/video0, dashboard on port 8501)
docker run -it --rm --runtime nvidia --ipc=host --device /dev/video0 -p 8501:8501 \
    -v ~/rep-counter:/app -w /app ultralytics/ultralytics:latest-jetson-jetpack6 bash

# 2. inside the container: install the extras (the container is reset every time it stops)
pip install -r requirements.txt supervision
apt-get update && apt-get install -y ffmpeg

# 3. one-time: export the TensorRT engine
yolo export model=yolov8n-pose.pt format=engine half=True imgsz=640

# 4a. command line: count reps in a video
RC_MODEL=yolov8n-pose.engine python3 backend/rep_counter.py data/clips/pushup1.mp4 pushup

# 4b. or open the dashboard, then visit http://<jetson-ip>:8501
streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501

# evaluation on all clips in data/ground_truth.csv
RC_MODEL=yolov8n-pose.engine python3 backend/evaluate.py
```

A `Dockerfile` is included to build the image: `docker build -t repcounter .`

## Project structure

```
backend/rep_counter.py    pose, tracking, angle, state machine, outputs
backend/live_counter.py   webcam version, writes a preview frame for the dashboard
backend/evaluate.py       scores every clip against data/ground_truth.csv
backend/make_docs.py      builds the GIFs, plots and results table in this README
frontend/app.py           Streamlit dashboard
data/clips/               sample clips
data/ground_truth.csv     hand counts used for the evaluation
docs/                     images, GIFs and the presentation
results/                  generated outputs (videos, CSV files)
```

Each run writes `results/<name>_reps.csv` (one row per rep: start, end, duration, min and max angle, full or partial), `<name>_angles.csv` and `<name>_annotated.mp4`.

## Limits

- One person is counted at a time (the largest one in view).
- The whole body must be visible, and the camera should stay still.
- The thresholds are fixed per exercise. Very different camera angles may need small changes in `EXERCISES` inside `rep_counter.py`.
