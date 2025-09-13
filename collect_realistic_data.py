import cv2
import mediapipe as mp
import numpy as np
import os
import time
from datetime import datetime

print("🤟 REALISTIC HAND GESTURE DATA COLLECTION")
print("=" * 60)

# Configuration
GESTURES = ['bad', 'good', 'hello', 'hope', 'peace', 'wait']
SAMPLES_PER_GESTURE = 50  # More samples for better training
SAVE_EVERY_N_FRAMES = 3   # Save every 3rd frame to get variety

# Create directories
os.makedirs("realistic_data", exist_ok=True)
for gesture in GESTURES:
    os.makedirs(f"realistic_data/{gesture}", exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Different hand configurations for realism
HAND_CONFIGS = [
    {"max_num_hands": 1, "min_detection_confidence": 0.7},  # Default
    {"max_num_hands": 1, "min_detection_confidence": 0.5},  # More sensitive
    {"max_num_hands": 2, "min_detection_confidence": 0.6},  # Allow both hands
]

def get_gesture_instructions(gesture):
    """Provide specific instructions for each gesture"""
    instructions = {
        'bad': "👎 Show a 'thumbs down' gesture - extend thumb downward",
        'good': "👍 Show a 'thumbs up' gesture - extend thumb upward",
        'hello': "👋 Wave your hand side to side like saying hello",
        'hope': "🤞 Cross your fingers or make a hopeful gesture",
        'peace': "✌️ Show peace sign with index and middle fingers",
        'wait': "✋ Show open palm facing forward (wait/stop gesture)"
    }
    return instructions.get(gesture, f"Show the '{gesture}' gesture")

def collect_gesture_data(gesture, samples_needed):
    """Collect data for a specific gesture with multiple variations"""
    print(f"\n🎯 Collecting data for: {gesture.upper()}")
    print(f"📝 Instructions: {get_gesture_instructions(gesture)}")
    print(f"🎬 Target samples: {samples_needed}")
    print("-" * 50)

    collected_samples = 0
    frame_count = 0

    # Try different hand detection configurations for variety
    for config in HAND_CONFIGS:
        if collected_samples >= samples_needed:
            break

        print(f"\n🔧 Using detection config: {config}")
        hands = mp_hands.Hands(**config)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open webcam")
            return 0

        print("📹 Starting webcam... Press SPACE to start collecting")
        print("⏹️  Press ESC to stop current config")
        print("🎯 Show gesture naturally with different angles/positions")

        collecting = False
        last_save_time = 0

        while collected_samples < samples_needed:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            # Draw status information
            status_y = 30
            if collecting:
                cv2.putText(frame, f"RECORDING: {gesture.upper()}", (10, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                status_y += 40
                cv2.putText(frame, f"Samples: {collected_samples}/{samples_needed}",
                           (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, f"READY: {gesture.upper()}", (10, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2)
                status_y += 40
                cv2.putText(frame, "Press SPACE to start", (10, status_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

            # Draw hand landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    if collecting and frame_count % SAVE_EVERY_N_FRAMES == 0:
                        # Save frame with timestamp for uniqueness
                        timestamp = int(time.time() * 1000)
                        filename = f"realistic_data/{gesture}/{gesture}_{timestamp}_{collected_samples}.jpg"
                        cv2.imwrite(filename, frame)
                        collected_samples += 1
                        print(f"💾 Saved: {filename}")
                        last_save_time = time.time()

            frame_count += 1

            # Display collection progress
            if collecting:
                progress = collected_samples / samples_needed
                cv2.rectangle(frame, (10, frame.shape[0] - 30),
                            (int(10 + progress * (frame.shape[1] - 20)), frame.shape[0] - 10),
                            (0, 255, 0), -1)

            cv2.imshow("Realistic Gesture Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE key
                collecting = not collecting
                if collecting:
                    print("▶️  Started collecting...")
                else:
                    print("⏸️  Paused collecting")
            elif key == 27:  # ESC key
                break

        cap.release()
        cv2.destroyAllWindows()
        hands.close()

    return collected_samples

def main():
    """Main data collection workflow"""
    print("🎬 REALISTIC GESTURE DATA COLLECTION SESSION")
    print("=" * 60)
    print("This script will help you collect diverse, realistic gesture data")
    print("Tips for realistic data collection:")
    print("• Use different lighting conditions")
    print("• Vary hand angles and distances")
    print("• Try different backgrounds")
    print("• Include natural hand variations")
    print("• Collect from multiple people if possible")
    print("=" * 60)

    total_collected = 0

    for gesture in GESTURES:
        samples_collected = collect_gesture_data(gesture, SAMPLES_PER_GESTURE)
        total_collected += samples_collected
        print(f"✅ {gesture.upper()}: {samples_collected}/{SAMPLES_PER_GESTURE} samples collected")

        if samples_collected < SAMPLES_PER_GESTURE:
            print(f"⚠️  Warning: Only collected {samples_collected} samples for {gesture}")
            print("   Consider collecting more data for better model performance")

    print("\n" + "=" * 60)
    print("🎉 DATA COLLECTION COMPLETE!")
    print("=" * 60)
    print(f"📊 Total samples collected: {total_collected}")
    print(f"🎯 Target samples: {len(GESTURES) * SAMPLES_PER_GESTURE}")
    print(f"📁 Data saved to: realistic_data/")

    # Summary statistics
    print("\n📈 Collection Summary:")
    for gesture in GESTURES:
        gesture_dir = f"realistic_data/{gesture}"
        if os.path.exists(gesture_dir):
            count = len([f for f in os.listdir(gesture_dir) if f.endswith('.jpg')])
            print(f"   {gesture.upper()}: {count} samples")

    print("\n💡 Next Steps:")
    print("1. Review collected images for quality")
    print("2. Run data augmentation: python scripts/augment.py")
    print("3. Retrain model: python scripts/train_model.py")
    print("4. Test improved model: python test_gestures.py")

    print("\n🎯 Your realistic gesture dataset is ready!")

if __name__ == "__main__":
    main()