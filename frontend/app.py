"""RepCounter dashboard: pick an exercise, choose or upload a video (or use the live camera),
run the counter, review the reps."""
import glob
import json
import os
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, "backend")
from rep_counter import EXERCISES  # thresholds, used only to draw the plot

EXERCISE_NAMES = {"Push-ups": "pushup", "Squats": "squat", "Bicep curls": "curl"}
CLIP_PREFIX = {"pushup": "pushup", "squat": "squat", "curl": "bicepcurl"}
ENGINE = "yolov8n-pose.engine"
OUT = "results"
UPLOADS = "data/uploads"
LIVE_FRAME, LIVE_STATUS, LIVE_STOP = f"{OUT}/live_frame.jpg", f"{OUT}/live_status.json", f"{OUT}/live_stop"

# colour palette: one colour per exercise, used everywhere on the page
INK, VIOLET, CORAL, TEAL, SUN, BLUE = "#1B1740", "#6C47FF", "#FF6B57", "#12B8A6", "#FFB020", "#2F7DE1"
ACCENT = {"pushup": VIOLET, "squat": CORAL, "curl": TEAL}
TINT = {"pushup": "#ECE7FF", "squat": "#FFE9E5", "curl": "#D9F5F1"}
GRAD = {"pushup": ("#5B3DF5", "#9B6BFF"), "squat": ("#F24B3A", "#FF9366"), "curl": ("#0C9C8A", "#3ED6BD")}


def run_counter(path, exercise, use_trt):
    """Run backend/rep_counter.py on one video and return the finished process."""
    env = dict(os.environ)
    if use_trt:
        env["RC_MODEL"] = ENGINE
    return subprocess.run([sys.executable, "backend/rep_counter.py", path, exercise],
                          capture_output=True, text=True, env=env)


def web_video(name):
    """Convert the annotated video to H.264 so the browser can play it."""
    src, dst = f"{OUT}/{name}_annotated.mp4", f"{OUT}/{name}_web.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-preset", "veryfast", "-movflags", "+faststart", dst])
    return dst


def angle_plot(name, exercise, reps):
    """Joint angle over time, with the two thresholds and every counted rep shaded."""
    ang = pd.read_csv(f"{OUT}/{name}_angles.csv")
    cfg, accent = EXERCISES[exercise], ACCENT[exercise]
    bg, grid, muted = "#FFFFFF", "#EEEAFB", "#6B6592"
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.plot(ang["time_s"], ang["angle"], lw=2.2, color=accent)
    ax.axhline(cfg["start"], color=CORAL, ls="--", lw=1, label=f"rep starts below {cfg['start']}°")
    ax.axhline(cfg["end"], color=BLUE, ls="--", lw=1, label=f"rep ends above {cfg['end']}°")
    for _, r in reps.iterrows():
        full = r["quality"] == "full"
        ax.axvspan(r["start_s"], r["end_s"], color=accent if full else SUN, alpha=0.16 if full else 0.3, lw=0)
        ax.text((r["start_s"] + r["end_s"]) / 2, 183, str(int(r["rep"])), ha="center",
                fontsize=9, color=INK, fontweight="bold")
    ax.set_ylim(0, 195)
    ax.set_xlabel("time (s)", color=muted)
    ax.set_ylabel("joint angle (degrees)", color=muted)
    ax.tick_params(colors=muted)
    ax.grid(color=grid, alpha=0.8, lw=0.7)
    for sp in ax.spines.values():
        sp.set_color(grid)
    ax.legend(loc="lower right", fontsize=8, facecolor=bg, edgecolor="none", labelcolor=muted)
    fig.tight_layout()
    return fig


def card(label, value, color=INK, cls="", accent=VIOLET, grad=None):
    """One rounded info card (HTML). A 'big' card gets a gradient background."""
    style = f"--c:{accent};"
    if grad:
        style += f"background:linear-gradient(135deg,{grad[0]},{grad[1]});"
    return (f'<div class="card {cls}" style="{style}"><div class="lab">{label}</div>'
            f'<div class="val" style="color:{color}">{value}</div></div>')


def rep_strip(reps):
    """One coloured bubble per rep: teal = full rep, orange = partial rep."""
    pills = [f'<div class="pill {"full" if r["quality"] == "full" else "partial"}" '
             f'style="animation-delay:{i * 0.05:.2f}s" '
             f'title="rep {int(r["rep"])}: {r["duration_s"]:.1f} s, lowest angle {int(r["min_angle"])}°">'
             f'{int(r["rep"])}</div>' for i, (_, r) in enumerate(reps.iterrows())]
    return '<div class="strip">' + "".join(pills) + "</div>"


# Two key poses per exercise (x, y in a 160 x 116 box). The figure moves between them.
POSES = {
    "pushup": dict(floor=96, dur=2.2, track="elbow",
                   a=dict(head=(112, 56), shoulder=(100, 62), elbow=(102, 77), wrist=(104, 92),
                          hip=(62, 76), knee=(43, 83), ankle=(24, 90)),
                   b=dict(head=(112, 76), shoulder=(100, 80), elbow=(86, 86), wrist=(104, 92),
                          hip=(68, 84), knee=(46, 87), ankle=(24, 90))),
    "squat": dict(floor=104, dur=2.6, track="knee",
                  a=dict(head=(60, 12), shoulder=(60, 24), elbow=(70, 28), wrist=(82, 28),
                         hip=(60, 54), knee=(60, 80), ankle=(60, 104)),
                  b=dict(head=(74, 44), shoulder=(68, 54), elbow=(79, 56), wrist=(91, 56),
                         hip=(49, 77), knee=(74, 85), ankle=(60, 104))),
    "curl": dict(floor=104, dur=1.8, track="elbow",
                 a=dict(head=(60, 12), shoulder=(60, 24), elbow=(67, 40), wrist=(69, 57),
                        hip=(60, 54), knee=(60, 80), ankle=(60, 104)),
                 b=dict(head=(60, 12), shoulder=(60, 24), elbow=(67, 40), wrist=(82, 30),
                        hip=(60, 54), knee=(60, 80), ankle=(60, 104))),
}
BONES = [("head", "shoulder"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"),
         ("shoulder", "elbow"), ("elbow", "wrist")]


def exercise_svg(kind, ink=INK, joint=None, track=SUN, ground="#D8D2F0"):
    """Animated stick-figure skeleton doing one exercise; the measured joint is highlighted."""
    p = POSES[kind]
    a, b = p["a"], p["b"]
    joint = joint or ACCENT[kind]

    def anim(attr, v1, v2):
        return (f'<animate attributeName="{attr}" values="{v1};{v2};{v1}" keyTimes="0;0.5;1" '
                f'calcMode="spline" keySplines="0.45 0 0.55 1;0.45 0 0.55 1" '
                f'dur="{p["dur"]}s" repeatCount="indefinite"/>')

    parts = [f'<line x1="8" y1="{p["floor"] + 5}" x2="152" y2="{p["floor"] + 5}" '
             f'stroke="{ground}" stroke-width="2" stroke-linecap="round"/>']
    for j, k in BONES:
        parts.append(
            f'<line x1="{a[j][0]}" y1="{a[j][1]}" x2="{a[k][0]}" y2="{a[k][1]}" stroke="{ink}" '
            f'stroke-width="3" stroke-linecap="round">'
            + anim("x1", a[j][0], b[j][0]) + anim("y1", a[j][1], b[j][1])
            + anim("x2", a[k][0], b[k][0]) + anim("y2", a[k][1], b[k][1]) + "</line>")
    for name, pt in a.items():
        r, fill = (8, "none") if name == "head" else (3.8, joint)
        stroke = f' stroke="{ink}" stroke-width="3"' if name == "head" else ""
        if name == p["track"]:
            r, fill = 6, track
        parts.append(f'<circle cx="{pt[0]}" cy="{pt[1]}" r="{r}" fill="{fill}"{stroke}>'
                     + anim("cx", pt[0], b[name][0]) + anim("cy", pt[1], b[name][1]) + "</circle>")
    return f'<svg viewBox="0 0 160 116" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


def steps_html(steps):
    """Vertical flow: step 1, arrow down, step 2, arrow down, step 3."""
    arrow = (f'<div class="arrow"><svg width="26" height="30" viewBox="0 0 26 30"><path d="M13 3 V21 '
             f'M5 14 L13 23 L21 14" stroke="{VIOLET}" stroke-width="3" fill="none" stroke-linecap="round" '
             f'stroke-linejoin="round"><animateTransform attributeName="transform" type="translate" '
             f'values="0 0;0 3;0 0" dur="1.4s" repeatCount="indefinite"/></path></svg></div>')
    items = [f'<div class="step"><div class="num">{i}</div><div class="stxt">{t}</div></div>'
             for i, t in enumerate(steps, 1)]
    return '<div class="flow">' + arrow.join(items) + "</div>"


def quality_color(v):
    """Table cell colour: teal for a full rep, coral for a partial rep."""
    return f"color: {TEAL}; font-weight: 700" if v == "full" else f"color: {CORAL}; font-weight: 700"


@st.fragment(run_every=0.4)
def live_panel():
    """Live preview: the latest annotated camera frame and the running count."""
    proc = st.session_state.get("live_proc")
    if proc is not None and proc.poll() is not None:
        log = open(f"{OUT}/live.log").read()[-800:] if os.path.exists(f"{OUT}/live.log") else ""
        st.error("The camera process stopped. Press **Stop and show results**.\n\n" + log)
        return
    try:
        status = json.load(open(LIVE_STATUS))
    except (OSError, ValueError):
        status = {}
    kind = st.session_state.get("live_meta", {}).get("exercise", "pushup")
    angle = status.get("angle")
    st.markdown('<div class="livebadge"><span class="dot"></span>LIVE</div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].markdown(card("Reps so far", status.get("count", "-"), "#FFFFFF", "big", ACCENT[kind], GRAD[kind]),
                  unsafe_allow_html=True)
    c[1].markdown(card("Joint angle", "-" if angle is None else angle, INK, "", VIOLET), unsafe_allow_html=True)
    c[2].markdown(card("Phase", status.get("state", "-"), INK, "", CORAL), unsafe_allow_html=True)
    c[3].markdown(card("Speed (FPS)", status.get("fps", "-"), INK, "", BLUE), unsafe_allow_html=True)
    st.write("")
    if os.path.exists(LIVE_FRAME):
        with open(LIVE_FRAME, "rb") as fh:
            st.image(fh.read(), width=720)
    else:
        st.info("Starting the camera... this takes a few seconds.")


st.set_page_config(page_title="RepCounter", layout="wide")
CSS = """
<style>
.block-container {padding-top: 4rem; max-width: 1250px;}
@keyframes flow {0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} 100% {background-position: 0% 50%;}}
@keyframes rise {from {opacity: 0; transform: translateY(10px);} to {opacity: 1; transform: none;}}
@keyframes pop {from {opacity: 0; transform: scale(.4);} to {opacity: 1; transform: scale(1);}}
@keyframes pulse {0% {box-shadow: 0 0 0 0 rgba(255,60,60,.6);} 70% {box-shadow: 0 0 0 9px rgba(255,60,60,0);} 100% {box-shadow: 0 0 0 0 rgba(255,60,60,0);}}
.hero {position: relative; overflow: hidden; display: flex; align-items: center; justify-content: space-between;
       gap: 20px; border-radius: 22px; padding: 26px 36px; margin-bottom: 24px; color: #fff;
       background: linear-gradient(120deg, #4F34E0, #7B3FE4, #C23A8C, #E8574B, #4F34E0);
       background-size: 300% 300%; animation: flow 16s ease infinite;
       box-shadow: 0 10px 30px rgba(92,60,220,.28);}
.hero::before {content: ""; position: absolute; width: 260px; height: 260px; border-radius: 50%;
       background: rgba(255,255,255,.10); top: -110px; left: 38%;}
.hero::after {content: ""; position: absolute; width: 180px; height: 180px; border-radius: 50%;
       background: rgba(255,255,255,.08); bottom: -90px; right: 22%;}
.hero > * {position: relative; z-index: 1;}
.hero .title {font-size: 2.9rem; font-weight: 800; letter-spacing: -1.2px; line-height: 1.05;}
.hero .sub {margin: 8px 0 16px 0; color: rgba(255,255,255,.92); font-size: 1.08rem;}
.hero svg {width: 280px; height: 160px; flex: none;}
.chip {display: inline-block; padding: 3px 14px; margin: 0 8px 4px 0; border-radius: 999px;
       background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.38);
       font-size: .8rem; color: #fff;}
.card {background: #fff; border: 1px solid #E6E1FA; border-top: 4px solid var(--c, #6C47FF);
       border-radius: 16px; padding: 16px 18px; height: 100%; animation: rise .5s both;
       box-shadow: 0 4px 14px rgba(60,40,160,.08); transition: transform .2s, box-shadow .2s;}
.card:hover {transform: translateY(-3px); box-shadow: 0 10px 24px rgba(60,40,160,.16);}
.card .lab {color: #6B6592; font-size: .75rem; text-transform: uppercase; letter-spacing: .09em;}
.card .val {font-size: 2.1rem; font-weight: 800; line-height: 1.25; color: #1B1740;}
.card .txt {color: #5B5680; font-size: .92rem; margin-top: 4px;}
.card.big {border: none; color: #fff;}
.card.big .lab {color: rgba(255,255,255,.85);}
.card.big .val {font-size: 2.8rem;}
.card.ex svg {width: 100%; height: 165px; margin-bottom: 6px;}
.ptitle {color: #6B6592; font-size: .78rem; text-transform: uppercase; letter-spacing: .09em; margin: 6px 0 8px 2px;}
.badge {display: inline-block; padding: 2px 13px; border-radius: 999px; font-size: .8rem; font-weight: 700;
        color: #fff; vertical-align: middle;}
.strip {display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 18px 0;}
.pill {width: 38px; height: 38px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
       color: #fff; font-weight: 800; font-size: .9rem; animation: pop .45s both; cursor: default;
       box-shadow: 0 3px 8px rgba(20,20,60,.15);}
.pill.full {background: linear-gradient(135deg, #12B8A6, #34D3A5);}
.pill.partial {background: linear-gradient(135deg, #FF8A3D, #FFB020);}
.livebadge {display: inline-flex; align-items: center; gap: 8px; font-weight: 800; letter-spacing: .12em;
        color: #E5322D; background: #FFECEB; border: 1px solid #FFC9C6; border-radius: 999px;
        padding: 3px 14px; margin-bottom: 12px; font-size: .85rem;}
.livebadge .dot {width: 10px; height: 10px; border-radius: 50%; background: #FF3C3C; animation: pulse 1.4s infinite;}
.flow {display: flex; flex-direction: column; align-items: center;}
.step {display: flex; align-items: center; gap: 16px; width: 100%; background: #fff; border: 1px solid #E6E1FA;
       border-radius: 16px; padding: 14px 20px; box-shadow: 0 4px 14px rgba(60,40,160,.08); animation: rise .5s both;}
.step .num {flex: none; width: 40px; height: 40px; border-radius: 50%; color: #fff; font-weight: 800; font-size: 1.1rem;
            background: linear-gradient(135deg, #5B3DF5, #E2488F); display: flex; align-items: center; justify-content: center;}
.step .stxt {color: #1B1740; font-size: 1rem;}
.arrow {height: 36px; display: flex; align-items: center;}
video, [data-testid="stImage"] img {border-radius: 14px; box-shadow: 0 6px 18px rgba(60,40,160,.14);}
[data-testid="stSidebar"] {border-right: 1px solid #E0DAF7;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(f"""
<div class="hero">
  <div>
    <div class="title">RepCounter</div>
    <div class="sub">Counts every rep so you don't have to, and checks how deep each one goes.</div>
    <span class="chip">YOLOv8n-pose</span><span class="chip">TensorRT FP16</span>
    <span class="chip">ByteTrack</span><span class="chip">Jetson Orin Nano</span>
  </div>
  {exercise_svg("pushup", ink="#FFFFFF", joint="#FFE3A8", track="#FFD23F", ground="rgba(255,255,255,.45)")}
</div>
""", unsafe_allow_html=True)

# ---------------- sidebar: choose the exercise and the video ----------------
with st.sidebar:
    st.markdown("### Settings")
    label = st.selectbox("Exercise", list(EXERCISE_NAMES))
    exercise = EXERCISE_NAMES[label]
    source = st.radio("Video source", ["Sample clips", "Upload video", "Live camera"])
    clip_path = None
    if source == "Sample clips":
        clips = sorted(p for p in glob.glob("data/clips/*")
                       if os.path.basename(p).startswith(CLIP_PREFIX[exercise]))
        if clips:
            clip_path = st.selectbox("Clip", clips, format_func=os.path.basename)
        else:
            st.info("No sample clips for this exercise.")
    elif source == "Upload video":
        up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv"])
        if up is not None:
            os.makedirs(UPLOADS, exist_ok=True)
            clip_path = f"{UPLOADS}/upload{os.path.splitext(up.name)[1]}"
            with open(clip_path, "wb") as fh:
                fh.write(up.getbuffer())
    have_engine = os.path.exists(ENGINE)
    use_trt = st.checkbox("Use TensorRT engine (faster)", value=have_engine, disabled=not have_engine)
    live_running = st.session_state.get("live_proc") is not None
    if source == "Live camera" or live_running:      # keep Stop reachable while the camera runs
        run = False
        start = st.button("Start camera", type="primary", disabled=live_running)
        stop = st.button("Stop and show results", disabled=not live_running)
    else:
        start = stop = False
        run = st.button("Run counter", type="primary", disabled=clip_path is None)

# ---------------- run the counter on a video ----------------
if run:
    with st.spinner("Counting reps..."):
        proc = run_counter(clip_path, exercise, use_trt)
        if proc.returncode != 0:
            st.session_state.pop("result", None)
            st.error("The counter failed:\n\n" + proc.stderr[-800:])
        else:
            name = os.path.splitext(os.path.basename(clip_path))[0]
            m = re.search(r"FPS=([\d.]+)", proc.stdout)
            st.session_state["result"] = dict(name=name, exercise=exercise, label=label,
                                              fps=float(m.group(1)) if m else None,
                                              video=web_video(name))

# ---------------- live camera: start and stop ----------------
if start:
    subprocess.run(["pkill", "-f", "backend/live_counter.py"])   # free the camera if an old run is left
    for f in (LIVE_STOP, LIVE_FRAME, LIVE_STATUS):               # clean up the previous live run
        if os.path.exists(f):
            os.remove(f)
    os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ)
    if use_trt:
        env["RC_MODEL"] = ENGINE
    log = open(f"{OUT}/live.log", "w")
    st.session_state["live_proc"] = subprocess.Popen(
        [sys.executable, "backend/live_counter.py", exercise],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    st.session_state["live_meta"] = dict(exercise=exercise, label=label)
    st.session_state.pop("result", None)
    st.session_state.pop("live_error", None)
    st.rerun()

if stop and st.session_state.get("live_proc") is not None:
    proc = st.session_state.pop("live_proc")
    meta = st.session_state.pop("live_meta")
    open(LIVE_STOP, "w").close()                                 # tell the camera process to finish
    with st.spinner("Saving the recording..."):
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
        if proc.returncode != 0 or not os.path.exists(f"{OUT}/live_reps.csv"):
            st.session_state["live_error"] = "The camera run failed:\n\n" + open(f"{OUT}/live.log").read()[-800:]
        else:
            try:
                fps = json.load(open(LIVE_STATUS)).get("fps")
            except (OSError, ValueError):
                fps = None
            st.session_state["result"] = dict(name="live", exercise=meta["exercise"],
                                              label=meta["label"], fps=fps, video=web_video("live"))
    st.rerun()                                                   # redraw the sidebar buttons

# ---------------- show the results ----------------
if st.session_state.get("live_error"):
    st.error(st.session_state["live_error"])

res = st.session_state.get("result")
if st.session_state.get("live_proc") is not None:
    live_panel()
elif res is None:
    # empty state: the three exercises (animated, one colour each), then the three steps
    e = st.columns(3)
    for col, (kind, name, text) in zip(e, [
            ("pushup", "Push-ups", "Elbow angle, filmed from the side."),
            ("squat", "Squats", "Knee angle, side or angled view."),
            ("curl", "Bicep curls", "Elbow angle, arm clearly visible.")]):
        col.markdown(f'<div class="card ex" style="--c:{ACCENT[kind]}; background:{TINT[kind]}">'
                     f'{exercise_svg(kind)}<div class="lab">{name}</div>'
                     f'<div class="txt">{text}</div></div>', unsafe_allow_html=True)
    st.write("")
    mid = st.columns([1, 1.6, 1])[1]
    mid.markdown(steps_html(["Pick an exercise and a video in the sidebar.",
                             "Press Run counter.",
                             "Review the annotated video, the angle plot and the rep table."]),
                 unsafe_allow_html=True)
else:
    kind = res["exercise"]
    reps = pd.read_csv(f"{OUT}/{res['name']}_reps.csv")
    full = int((reps["quality"] == "full").sum())
    st.markdown(f'### {res["label"]} &nbsp; <span class="badge" style="background:{ACCENT[kind]}">'
                f'{res["name"]}</span>', unsafe_allow_html=True)
    avg = f"{reps['duration_s'].mean():.2f}" if len(reps) else "-"
    fps = f"{res['fps']:.1f}" if res["fps"] else "-"
    c = st.columns([1.3, 1, 1, 1, 1])
    c[0].markdown(card("Total reps", len(reps), "#FFFFFF", "big", ACCENT[kind], GRAD[kind]), unsafe_allow_html=True)
    c[1].markdown(card("Full reps", full, TEAL, "", TEAL), unsafe_allow_html=True)
    c[2].markdown(card("Partial reps", len(reps) - full, CORAL, "", CORAL), unsafe_allow_html=True)
    c[3].markdown(card("Avg sec / rep", avg, INK, "", VIOLET), unsafe_allow_html=True)
    c[4].markdown(card("Speed (FPS)", fps, INK, "", BLUE), unsafe_allow_html=True)
    st.write("")

    if len(reps):
        st.markdown('<div class="ptitle">Rep by rep (teal = full, orange = partial)</div>', unsafe_allow_html=True)
        st.markdown(rep_strip(reps), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="ptitle">Annotated video</div>', unsafe_allow_html=True)
        st.video(res["video"])
    with right:
        st.markdown('<div class="ptitle">Joint angle over time</div>', unsafe_allow_html=True)
        st.pyplot(angle_plot(res["name"], res["exercise"], reps))

    st.markdown('<div class="ptitle">Reps</div>', unsafe_allow_html=True)
    if len(reps):
        styled = reps.style.format({"start_s": "{:.2f}", "end_s": "{:.2f}", "duration_s": "{:.2f}"})
        styled = (getattr(styled, "map", None) or styled.applymap)(quality_color, subset=["quality"])
        st.dataframe(styled, hide_index=True)
        st.download_button("Download reps CSV", reps.to_csv(index=False),
                           file_name=f"{res['name']}_reps.csv", mime="text/csv")
    else:
        st.warning("No reps were counted in this video.")
    with st.expander("How reps are counted"):
        st.write("A rep starts when the joint angle drops below the red line and ends when it rises "
                 "above the blue line. A rep is **full** if the lowest angle reached the target depth, "
                 "otherwise it is **partial**. Two different lines stop small jitter from counting twice.")
