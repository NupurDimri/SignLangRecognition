
from collections import deque, Counter

import streamlit as st
import cv2
import mediapipe as mp
import joblib
import pandas as pd
import pyttsx3

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

.block-container {
    padding-top: 2rem;
}

.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #243b53;
}

.subtitle {
    color: #627d98;
    font-size: 16px;
}

.metric-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e1e8f0;
    text-align: center;
}

.metric-value {
    font-size: 32px;
    font-weight: bold;
    color: #2563eb;
}

.metric-label {
    color: #627d98;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD TRAINED MODEL
# ---------------------------------

model = joblib.load("models/sign_language_model.pkl")

CONFIDENCE_THRESHOLD = 70

# ---------------------------------
# SESSION STATE
# ---------------------------------

if "word" not in st.session_state:
    st.session_state.word = ""

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = "No hand detected"

if "confidence" not in st.session_state:
    st.session_state.confidence = 0.0

# ---------------------------------
# MEDIAPIPE SETUP
# ---------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ---------------------------------
# VIDEO PROCESSOR
# ---------------------------------

class SignLanguageProcessor(VideoProcessorBase):

    def __init__(self):

        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.prediction = "No hand detected"
        self.confidence = 0.0

        # Store last 10 predictions
        self.prediction_history = deque(maxlen=10)

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        results = self.hands.process(rgb_image)

        self.prediction = "No hand detected"
        self.confidence = 0.0

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                image,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract 63 landmark features
            row = []

            for landmark in hand.landmark:
                row.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            features = pd.DataFrame(
                [row],
                columns=model.feature_names_in_
            )

            # Get prediction probabilities
            probabilities = model.predict_proba(features)[0]

            best_index = probabilities.argmax()

            current_prediction = str(
                model.classes_[best_index]
            )

            # Store current prediction
            self.prediction_history.append(current_prediction)

            # Apply majority voting
            most_common = Counter(
                self.prediction_history
            ).most_common(1)[0]

            self.prediction = most_common[0]

            # Calculate confidence for selected letter
            letter_index = list(model.classes_).index(
                self.prediction
            )

            self.confidence = float(
                probabilities[letter_index] * 100
            )

            # Apply confidence threshold
            if self.confidence < CONFIDENCE_THRESHOLD:
                self.prediction = "Uncertain"

            # Display prediction
            cv2.putText(
                image,
                "Letter: " + self.prediction,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                "Confidence: {:.1f}%".format(self.confidence),
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

        else:

            # Clear history if no hand is detected
            self.prediction_history.clear()

        return frame.from_ndarray(
            image,
            format="bgr24"
        )

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("🤟 Sign Language AI")

st.sidebar.write(
    "Real-Time Sign Language Recognition System"
)

st.sidebar.divider()

st.sidebar.subheader("Project Details")

st.sidebar.write("**Algorithm:** Random Forest")
st.sidebar.write("**Hand Detection:** MediaPipe")
st.sidebar.write("**Image Processing:** OpenCV")
st.sidebar.write("**Classes:** 24 Alphabets")
st.sidebar.write("**Features:** 63 Landmarks")
st.sidebar.write("**Majority Voting:** Last 10 frames")
st.sidebar.write("**Confidence Threshold:** 70%")

st.sidebar.divider()

st.sidebar.info(
    "This application recognizes static alphabet hand gestures."
)

# ---------------------------------
# MAIN HEADER
# ---------------------------------

st.markdown(
    '<div class="main-title">Sign Language Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Convert hand gestures into text and speech using Machine Learning.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------
# CAMERA SECTION
# ---------------------------------

st.subheader("📷 Live Camera Recognition")

webrtc_ctx = webrtc_streamer(
    key="sign-language-recognition",
    video_processor_factory=SignLanguageProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

# ---------------------------------
# LIVE PREDICTION DISPLAY
# ---------------------------------

@st.fragment(run_every=1)
def show_prediction():

    prediction = "No hand detected"
    confidence = 0.0

    if webrtc_ctx.video_processor:

        prediction = webrtc_ctx.video_processor.prediction
        confidence = webrtc_ctx.video_processor.confidence

    st.session_state.last_prediction = prediction
    st.session_state.confidence = confidence

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">PREDICTED ALPHABET</div>
                <div class="metric-value">{prediction}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">PREDICTION CONFIDENCE</div>
                <div class="metric-value">{confidence:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.progress(
        min(max(confidence / 100, 0.0), 1.0)
    )

show_prediction()

# ---------------------------------
# WORD FORMATION
# ---------------------------------

st.divider()

st.subheader("✍️ Word and Sentence Formation")

st.text_area(
    "Generated Text",
    value=st.session_state.word,
    height=120,
    disabled=True,
    key="display_text"
)

col1, col2, col3, col4 = st.columns(4)

# ADD LETTER
with col1:

    if st.button("➕ Add Letter", use_container_width=True):

        letter = st.session_state.last_prediction

        if letter in model.classes_:

            st.session_state.word += str(letter)
            st.rerun()

        elif letter == "Uncertain":

            st.warning(
                "Prediction is uncertain. "
                "Please hold your hand gesture clearly."
            )

        else:

            st.warning("No hand detected.")

# ADD SPACE
with col2:

    if st.button("Space", use_container_width=True):

        st.session_state.word += " "
        st.rerun()

# DELETE
with col3:

    if st.button("Delete", use_container_width=True):

        st.session_state.word = st.session_state.word[:-1]
        st.rerun()

# CLEAR
with col4:

    if st.button("Clear", use_container_width=True):

        st.session_state.word = ""
        st.rerun()

# ---------------------------------
# TEXT TO SPEECH
# ---------------------------------

st.divider()

st.subheader("🔊 Text to Speech")

if st.button("Speak Text", use_container_width=True):

    if st.session_state.word.strip():

        try:

            engine = pyttsx3.init("sapi5")
            engine.setProperty("rate", 150)

            engine.say(st.session_state.word)
            engine.runAndWait()
            engine.stop()

            del engine

            st.success("Text spoken successfully!")

        except Exception as e:

            st.error("Speech error: " + str(e))

    else:

        st.warning("Please generate some text first.")

st.divider()

st.caption(
    "Sign Language Recognition | Python | MediaPipe | "
    "OpenCV | Random Forest | Streamlit"
)
