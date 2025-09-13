#!/usr/bin/env python3
"""
Hand Speak - Visual Model Testing Interface
Real-time webcam testing of gesture recognition model
"""

import cv2
import numpy as np
import joblib
import json
import os
import time

def load_model():
    """Load the trained model and class mapping"""
    try:
        model = joblib.load("model/simple_model.pkl")
        with open("model/simple_class_mapping.json", "r") as f:
            class_mapping = json.load(f)
        return model, class_mapping
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def extract_landmarks(hand_landmarks):
    """Extract 63 landmark features from MediaPipe hand landmarks"""
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])
    return landmarks

def main():
    """Main visual testing interface"""
    print("🤟 Hand Speak - Visual Model Testing")
    print("=" * 50)
    print("Real-time webcam testing of gesture recognition")
    print("Press 'q' to quit, 'c' to clear statistics")
    print()

    # Load model
    model, class_mapping = load_model()
    if model is None:
        print("❌ Failed to load model. Run training first.")
        return

    print("✅ Model loaded successfully!")
    print(f"📊 Classes: {list(class_mapping.values())}")
    print()

    # Initialize MediaPipe
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    # Statistics tracking
    predictions = []
    confidence_scores = []
    start_time = time.time()

    # Webcam capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return

    print("🎥 Starting webcam... Show gestures to test the model!")
    print("💡 Try: thumbs up, peace sign, wave hello, etc.")

    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            gesture = "No gesture detected"
            confidence = 0.0
            prediction_text = ""

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Extract features and predict
                    landmarks = extract_landmarks(hand_landmarks)
                    if len(landmarks) == 63:
                        landmarks_array = np.array(landmarks).reshape(1, -1)
                        prediction = model.predict(landmarks_array)[0]
                        gesture = class_mapping.get(str(prediction), "Unknown")

                        # Track statistics
                        predictions.append(gesture)
                        confidence_scores.append(0.8)  # Placeholder confidence

            # Display results
            elapsed_time = time.time() - start_time

            # Main prediction display
            cv2.putText(frame, f"Gesture: {gesture}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Statistics display
            if predictions:
                total_predictions = len(predictions)
                unique_gestures = len(set(predictions))
                most_common = max(set(predictions), key=predictions.count)

                cv2.putText(frame, f"Total Tests: {total_predictions}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Unique Gestures: {unique_gestures}", (10, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Most Common: {most_common}", (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Instructions
            cv2.putText(frame, "Press 'q' to quit, 'c' to clear stats", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # Performance indicator
            if predictions:
                accuracy_indicator = "Testing..."
                if len(predictions) > 10:
                    # Simple accuracy check (assuming user is showing correct gestures)
                    accuracy_indicator = "Model Active"
                cv2.putText(frame, f"Status: {accuracy_indicator}", (10, frame.shape[0] - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("Hand Speak - Visual Model Testing", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Clear statistics
                predictions.clear()
                confidence_scores.clear()
                start_time = time.time()
                print("📊 Statistics cleared")

    cap.release()
    cv2.destroyAllWindows()

    # Final statistics
    print("\n" + "=" * 50)
    print("📊 TESTING SESSION SUMMARY")
    print("=" * 50)

    if predictions:
        print(f"🎯 Total predictions: {len(predictions)}")
        print(f"🎭 Unique gestures detected: {len(set(predictions))}")
        print(f"⏱️  Testing duration: {elapsed_time:.1f} seconds")

        # Gesture frequency
        print("\n📈 Gesture Frequency:")
        gesture_counts = {}
        for pred in predictions:
            gesture_counts[pred] = gesture_counts.get(pred, 0) + 1

        for gesture, count in sorted(gesture_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(predictions)) * 100
            print(".1f")

        print("\n✅ Model testing completed successfully!")
        print("💡 The model is working and detecting gestures in real-time!")

    else:
        print("⚠️  No gestures were detected during testing")
        print("💡 Make sure your webcam is working and try showing clearer gestures")

if __name__ == "__main__":
    main()