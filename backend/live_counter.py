"""Live webcam mode: count reps from the camera until a stop file appears.

Usage: python3 backend/live_counter.py <pushup|squat|curl>
Environment: RC_CAM = camera index (default 0) or a video file used as a fake camera (testing).
While it runs it writes the latest annotated frame and the running count for the dashboard:
    results/live_frame.jpg   results/live_status.json
Creating the file results/live_stop ends the run; the video, rep table and angle trace are then
saved as results/live_annotated.mp4, live_reps.csv and live_angles.csv.
"""
import json
import os
import subprocess
import sys

import cv2

import rep_counter

OUT = "results"
FRAME, STATUS, STOP = f"{OUT}/live_frame.jpg", f"{OUT}/live_status.json", f"{OUT}/live_stop"
cam = os.environ.get("RC_CAM", "0")
cam = int(cam) if cam.isdigit() else cam        # camera index, or a file path for testing


def atomic_write(path, data, mode="w"):
    """Write to a temp file, then rename, so the dashboard never reads a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, mode) as fh:
        fh.write(data)
    os.replace(tmp, path)


def on_frame(frame, status):
    """Called for every frame: save the preview picture and the running count."""
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        atomic_write(FRAME, jpg.tobytes(), "wb")
    atomic_write(STATUS, json.dumps(status))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (STOP, FRAME, STATUS):             # clean up a previous run
        if os.path.exists(f):
            os.remove(f)
    rep_counter.set_exercise(sys.argv[1] if len(sys.argv) > 1 else "pushup")
    info = rep_counter.main(cam, OUT, name="live", live=True, on_frame=on_frame,
                            should_stop=lambda: os.path.exists(STOP))

    # the video was written at a nominal speed; re-time it to the real camera speed (and make it
    # playable in a browser)
    src, tmp = f"{OUT}/live_annotated.mp4", f"{OUT}/live_retimed.mp4"
    factor = info["nominal_fps"] / max(info["fps"], 1.0)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-vf", f"setpts=PTS*{factor:.4f}", "-r", f"{info['fps']:.2f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", tmp])
    if os.path.exists(tmp):
        os.replace(tmp, src)
