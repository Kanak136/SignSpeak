"""SignSpeak AI - web UI.  Upload a sign video, see the predicted word.

Install once:   pip install streamlit
Run from the project root:   streamlit run src/app.py
"""
import json
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf

from train_signspeak import featurize  # same features as training
from speech_to_sign import INDEX_PATH, load_index, make_playlist, match_text, transcribe

MODEL_PATH = "outputs/models/signspeak_local_seed42.keras"
CLASSES_PATH = "outputs/models/signspeak_classes.json"
HAND_MODEL = "models/hand_landmarker.task"


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH), json.load(open(CLASSES_PATH))


def extract(video_path):
    """Same landmark rules as training (slot 0 = Left, slot 1 = Right)."""
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(Path(HAND_MODEL).resolve())),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.5)
    cap = cv2.VideoCapture(str(video_path))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    frames = []
    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as lmk:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            f = np.zeros((2, 21, 3), np.float32)
            for lm, hd in zip(res.hand_landmarks or [], res.handedness or []):
                idx = {"Left": 0, "Right": 1}.get(hd[0].category_name)
                if idx is not None:
                    f[idx] = [[p.x, p.y, p.z] for p in lm]
            frames.append(f.reshape(-1))
    cap.release()
    if not frames or not w or not h:
        return None, None
    return np.stack(frames), w / h


def speak_in_browser(text):
    """Uses the browser's built-in voice, no extra install needed."""
    components.html(
        f"<script>const u=new SpeechSynthesisUtterance({json.dumps(text)});"
        "u.lang='en-IN';speechSynthesis.cancel();speechSynthesis.speak(u);</script>",
        height=0)


st.set_page_config(page_title="SignSpeak AI", page_icon="🤟", layout="centered")
st.title("🤟 SignSpeak AI")
st.caption("Indian Sign Language word recognition from video")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Confidence needed to show a word", 0.30, 0.95, 0.60, 0.05)
    speak = st.checkbox("Speak the word", value=True)
    st.markdown("---")
    if st.button("Clear sentence"):
        st.session_state.sentence = []

st.session_state.setdefault("sentence", [])
model_ok = Path(MODEL_PATH).exists()
if model_ok:
    model, classes = load_model()
    st.sidebar.write(f"Model knows **{len(classes)}** words")
    with st.sidebar.expander("Show all words"):
        st.write(", ".join(c.replace("_", " ") for c in classes))

tab_sign, tab_speech = st.tabs(["Sign → Word", "Speech → Sign"])

with tab_sign:
    if not model_ok:
        st.error(f"Model not found: {MODEL_PATH}. Train it first (train_signspeak.py).")
    else:
        upload = st.file_uploader("Upload a video of one sign", type=["mp4", "mov", "avi", "mkv"])
        if upload is not None:
            st.video(upload.getvalue())
            if st.button("Recognize sign", type="primary"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix) as t:
                    t.write(upload.getvalue())
                with st.spinner("Reading hand movements..."):
                    landmarks, aspect = extract(t.name)
                if landmarks is None or np.mean(np.any(landmarks != 0, axis=1)) < 0.1:
                    st.warning("Hands were almost never detected. Keep both hands clearly in view.")
                else:
                    prob = model.predict(featurize(landmarks, aspect, "local")[None], verbose=0)[0]
                    top = np.argsort(prob)[::-1][:5]
                    best, conf = classes[top[0]].replace("_", " "), float(prob[top[0]])
                    if conf >= threshold:
                        st.success(f"## {best.upper()}")
                        st.metric("Confidence", f"{conf:.0%}")
                        st.session_state.sentence.append(best)
                        if speak:
                            speak_in_browser(best)
                    else:
                        st.info(f"## NOT SURE\nBest guess was **{best}** at {conf:.0%}.")
                    st.subheader("Top 5 guesses")
                    st.bar_chart({classes[i].replace("_", " "): float(prob[i]) for i in top})

        if st.session_state.sentence:
            st.markdown("---")
            st.subheader("Sentence so far")
            st.write(" ".join(st.session_state.sentence))


with tab_speech:
    st.subheader("Speech → Sign")
    st.caption("Say or type a sentence. The words the system knows are played as sign clips.")
    index = load_index()
    if not index:
        st.warning("No sign clips yet. Run  python src/build_clip_library.py  once.")
    else:
        text_in = st.text_input("Type a sentence", placeholder="e.g. I am happy but the music is loud")
        audio = st.audio_input("...or record your voice") if hasattr(st, "audio_input") else None
        if st.button("Show signs", type="primary"):
            text = text_in.strip()
            if not text and audio is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as t:
                    t.write(audio.getvalue())
                try:
                    with st.spinner("Listening (the first time downloads the speech model)..."):
                        text = transcribe(t.name)
                except Exception as error:
                    st.error(f"Speech recognition failed: {error}")
            if not text:
                st.info("Type a sentence or record your voice first.")
            else:
                st.write(f"**Text:** {text}")
                matches, skipped = match_text(text, index.keys())
                words = [m["word"] for m in matches if m["word"]]
                if words:
                    st.video(str(make_playlist(words, index)))
                    st.success("Signs shown in order: " + " → ".join(words))
                else:
                    st.warning("None of these words has a stored sign.")
                st.dataframe(
                    [{"heard": m["heard"], "sign": m["word"] or "—", "match": m["how"]}
                     for m in matches], hide_index=True)
                missing = [m["heard"] for m in matches if not m["word"]]
                if missing:
                    st.info("No sign stored for: " + ", ".join(missing))
        with st.expander(f"Words that have a sign clip ({len(index)})"):
            st.write(", ".join(sorted(index)))