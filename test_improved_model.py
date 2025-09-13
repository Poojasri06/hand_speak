import os
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import json
from sklearn.metrics import classification_report, confusion_matrix

def load_model():
    """Load the improved model"""
    model_dir = "model"
    model_path = os.path.join(model_dir, "gesture_model_final.h5")
    mapping_path = os.path.join(model_dir, "class_mapping.json")

    if os.path.exists(model_path) and os.path.exists(mapping_path):
        model = tf.keras.models.load_model(model_path)
        with open(mapping_path, "r") as f:
            index_to_class = json.load(f)
        return model, index_to_class
    else:
        print("❌ Model not found. Please train the model first.")
        return None, None

def crop_hand(image):
    """Crop hand region from image"""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)

    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        h, w = image.shape[:2]
        x_coords = [lm.x for lm in results.multi_hand_landmarks[0].landmark]
        y_coords = [lm.y for lm in results.multi_hand_landmarks[0].landmark]
        x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
        y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)

        pad = 30
        x_min, x_max = max(0, x_min - pad), min(w, x_max + pad)
        y_min, y_max = max(0, y_min - pad), min(h, y_max + pad)

        return image[y_min:y_max, x_min:x_max]
    return image

def test_model_on_sample_images():
    """Test the model on a few sample images"""
    model, index_to_class = load_model()
    if model is None:
        return

    print("🧪 Testing improved model on sample images...")

    # Test on a few images from each class
    test_results = []

    for gesture in index_to_class.values():
        gesture_dir = f"hand_gesture_dataset/images/{gesture}"
        if os.path.exists(gesture_dir):
            # Get first image from each class
            images = [f for f in os.listdir(gesture_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            if images:
                img_path = os.path.join(gesture_dir, images[0])
                img = cv2.imread(img_path)

                if img is not None:
                    # Preprocess
                    img = crop_hand(img)
                    if img.size > 0:
                        img = cv2.resize(img, (224, 224))
                        img = img.astype(np.float32) / 255.0
                        img = np.expand_dims(img, axis=0)

                        # Predict
                        predictions = model.predict(img, verbose=0)
                        pred_class = np.argmax(predictions[0])
                        confidence = float(predictions[0][pred_class])
                        pred_gesture = index_to_class[str(pred_class)]

                        correct = pred_gesture == gesture
                        test_results.append({
                            'true': gesture,
                            'predicted': pred_gesture,
                            'confidence': confidence,
                            'correct': correct
                        })

                        status = "✅" if correct else "❌"
                        print(f"  {gesture}: {pred_gesture} ({confidence:.3f}) {status}")

    # Summary
    if test_results:
        accuracy = sum(1 for r in test_results if r['correct']) / len(test_results)
        avg_confidence = sum(r['confidence'] for r in test_results) / len(test_results)

        print("\n📊 TEST SUMMARY:")
        print(f"  Overall Accuracy: {accuracy:.3f}")
        print(f"  Average Confidence: {avg_confidence:.3f}")

        # Show confidence distribution
        confidences = [r['confidence'] for r in test_results]
        print(f"  Min Confidence: {min(confidences):.3f}")
        print(f"  Max Confidence: {max(confidences):.3f}")
        print(f"  Median Confidence: {np.median(confidences):.3f}")

        # Show most confident predictions
        sorted_results = sorted(test_results, key=lambda x: x['confidence'], reverse=True)
        print("\n🎯 TOP 5 MOST CONFIDENT PREDICTIONS:")
        for i, result in enumerate(sorted_results[:5]):
            print(f"{i+1}. {result['true']} -> {result['predicted']} ({result['confidence']:.3f})")

if __name__ == "__main__":
    test_model_on_sample_images()