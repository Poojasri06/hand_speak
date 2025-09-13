import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import json
import os
from PIL import Image
import threading
import time

# Set page config
st.set_page_config(
    page_title="Hand Speak - Gesture Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'index_to_class' not in st.session_state:
    st.session_state.index_to_class = None
if 'engine' not in st.session_state:
    st.session_state.engine = None

# Load model and class mapping
@st.cache_resource
def load_model():
    model_dir = "model"
    # Try improved model first, fallback to simple model
    model_paths = [
        os.path.join(model_dir, "gesture_model_final.h5"),
        os.path.join(model_dir, "simple_model.pkl")
    ]
    mapping_paths = [
        os.path.join(model_dir, "class_mapping.json"),
        os.path.join(model_dir, "simple_class_mapping.json")
    ]

    for model_path, mapping_path in zip(model_paths, mapping_paths):
        if os.path.exists(model_path) and os.path.exists(mapping_path):
            try:
                if model_path.endswith('.h5'):
                    # TensorFlow model
                    model = tf.keras.models.load_model(model_path)
                else:
                    # Scikit-learn model
                    import joblib
                    model = joblib.load(model_path)

                with open(mapping_path, "r", encoding="utf-8") as f:
                    index_to_class = json.load(f)
                return model, index_to_class
            except Exception as e:
                continue

    st.error("❌ No valid model found. Please train a model first.")
    return None, None

# Initialize TTS engine
@st.cache_resource
def init_tts():
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        return engine
    except ImportError:
        return None

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

def crop_hand(frame, hand_landmarks):
    h, w = frame.shape[:2]
    x_coords = [lm.x for lm in hand_landmarks.landmark]
    y_coords = [lm.y for lm in hand_landmarks.landmark]
    x_min, x_max = int(min(x_coords)*w), int(max(x_coords)*w)
    y_min, y_max = int(min(y_coords)*h), int(max(y_coords)*h)

    pad = 20
    x_min, x_max = max(0, x_min-pad), min(w, x_max+pad)
    y_min, y_max = max(0, y_min-pad), min(h, y_max+pad)

    return frame[y_min:y_max, x_min:x_max]

def speak_text(text):
    if st.session_state.engine:
        try:
            st.session_state.engine.say(text)
            st.session_state.engine.runAndWait()
        except Exception as e:
            st.error(f"⚠️ Speech error: {e}")

# Main app
def main():
    # Header with better styling
    st.markdown("""
    <div style='text-align: center; padding: 20px;'>
        <h1 style='color: #1f77b4; font-size: 3em; margin-bottom: 10px;'>🤟 Hand Speak</h1>
        <p style='font-size: 1.2em; color: #666; margin-bottom: 30px;'>Real-time gesture recognition with voice feedback</p>
    </div>
    """, unsafe_allow_html=True)

    # Load resources quietly
    if st.session_state.model is None:
        with st.spinner("🔄 Preparing gesture recognition..."):
            st.session_state.model, st.session_state.index_to_class = load_model()

    if st.session_state.engine is None:
        st.session_state.engine = init_tts()

    # Show main interface
    show_recognition()

def show_recognition():
    if not st.session_state.model:
        st.error("⚠️ Gesture recognition is not ready. Please check your setup.")
        return

    # Instructions
    st.markdown("""
    <div style='background-color: #f0f8ff; padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
        <h3 style='color: #2e86c1; margin-top: 0;'>📋 How to Use</h3>
        <ol style='color: #555;'>
            <li>Make sure your camera is enabled</li>
            <li>Position your hand clearly in front of the camera</li>
            <li>Click "Start Recognition" to begin</li>
            <li>Try different gestures to see them recognized</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    # Settings in a clean layout
    st.markdown("### ⚙️ Settings")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🎯 Detection Sensitivity**")
        confidence_threshold = st.slider("Minimum confidence", 0.1, 1.0, 0.7,
                                       help="Higher values = more accurate but fewer detections")

    with col2:
        st.markdown("**👁️ Visual Options**")
        show_landmarks = st.checkbox("Show hand landmarks", value=True,
                                   help="Display hand skeleton on video")

    with col3:
        st.markdown("**🔊 Audio Feedback**")
        enable_speech = st.checkbox("Voice announcements", value=True,
                                  help="Speak detected gestures aloud")

    # Main video area
    st.markdown("### 📹 Live Camera Feed")
    video_placeholder = st.empty()

    # Status and results
    status_col, result_col = st.columns([1, 2])
    with status_col:
        status_placeholder = st.empty()
    with result_col:
        result_placeholder = st.empty()

    # Control buttons with better styling
    st.markdown("### 🎮 Controls")

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        if st.button("🎬 Start Recognition", type="primary", use_container_width=True):
            status_placeholder.success("🎥 Starting camera...")
            run_recognition(confidence_threshold, show_landmarks, enable_speech,
                          60, video_placeholder, status_placeholder, result_placeholder)

    with col2:
        if st.button("⏹️ Stop", use_container_width=True):
            status_placeholder.info("⏹️ Stopped")
            st.rerun()

    with col3:
        if st.button("🔄 Restart", use_container_width=True):
            st.rerun()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9em;'>
        <p>Supported gestures: hello, good, bad, love, peace, wait, number_1-5</p>
        <p>💡 Tip: Ensure good lighting and clear hand positioning for best results</p>
    </div>
    """, unsafe_allow_html=True)

def run_recognition(confidence_threshold, show_landmarks, enable_speech, cooldown_time,
                   video_placeholder, status_placeholder, result_placeholder):
    cap = cv2.VideoCapture(0)
    last_gesture = None
    last_confidence = 0
    cooldown = 0
    gesture_count = 0

    if not cap.isOpened():
        status_placeholder.error("❌ Camera not accessible. Please check your camera permissions.")
        return

    status_placeholder.success("✅ Camera connected! Starting gesture recognition...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                status_placeholder.error("❌ Camera feed lost")
                break

            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)

            gesture = "No gesture detected"
            confidence = 0
            confidence_color = "#ff6b6b"  # Red for low confidence

            if result.multi_hand_landmarks:
                handLms = result.multi_hand_landmarks[0]
                if show_landmarks:
                    mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                hand_roi = crop_hand(frame, handLms)
                if hand_roi.size > 0:
                    # Handle different model types
                    if hasattr(st.session_state.model, 'predict_proba'):
                        # Scikit-learn model
                        hand_roi = cv2.resize(hand_roi, (64, 64))
                        hand_roi_flat = hand_roi.flatten()
                        pred = st.session_state.model.predict([hand_roi_flat])[0]
                        confidence = 0.8
                    else:
                        # TensorFlow model
                        hand_roi = cv2.resize(hand_roi, (224, 224))
                        hand_roi = hand_roi.astype(np.float32) / 255.0
                        hand_roi = np.expand_dims(hand_roi, axis=0)

                        predictions = st.session_state.model.predict(hand_roi, verbose=0)
                        pred = np.argmax(predictions[0])
                        confidence = float(predictions[0][pred])

                    gesture = st.session_state.index_to_class[str(pred)]

                    # Set confidence color based on value
                    if confidence > 0.8:
                        confidence_color = "#51cf66"  # Green
                    elif confidence > 0.6:
                        confidence_color = "#ffd43b"  # Yellow
                    else:
                        confidence_color = "#ff6b6b"  # Red

                # Voice feedback - improved for every gesture change
                if (enable_speech and confidence > confidence_threshold and
                    gesture != last_gesture and cooldown <= 0):
                    try:
                        # Use a separate thread to avoid blocking the video feed
                        def speak_async():
                            try:
                                speak_text(gesture)
                            except Exception as e:
                                print(f"Audio error: {e}")

                        threading.Thread(target=speak_async, daemon=True).start()
                        last_gesture = gesture
                        gesture_count += 1
                        cooldown = cooldown_time
                    except Exception as e:
                        print(f"Speech thread error: {e}")

            cooldown = max(0, cooldown - 1)

            # Display results on frame
            cv2.putText(frame, f"{gesture}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(frame, f"{gesture}", (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)

            if confidence > 0:
                cv2.putText(frame, f"Confidence: {confidence:.1%}", (20, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Update status and results
            status_placeholder.info(f"🎥 Detecting... | Gestures recognized: {gesture_count}")

            # Show current result with color coding
            result_placeholder.markdown(f"""
            <div style='background-color: #f8f9fa; padding: 15px; border-radius: 10px; border-left: 5px solid {confidence_color};'>
                <h4 style='margin: 0; color: #2c3e50;'>Current Detection</h4>
                <p style='font-size: 1.2em; font-weight: bold; margin: 5px 0; color: {confidence_color};'>
                    {gesture}
                </p>
                <p style='margin: 0; color: #666;'>
                    Confidence: <span style='color: {confidence_color}; font-weight: bold;'>{confidence:.1%}</span>
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Convert and display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            video_placeholder.image(pil_image, channels="RGB", use_container_width=True)

            time.sleep(0.05)  # Slightly longer delay for better UX

    except Exception as e:
        status_placeholder.error(f"❌ Recognition error: {str(e)}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        status_placeholder.info("⏹️ Recognition stopped")

if __name__ == "__main__":
    main()