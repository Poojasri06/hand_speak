#!/usr/bin/env python3
"""
Hand Speak - Model Bias Diagnostic
Diagnose why model only predicts certain gestures
"""

import cv2
import numpy as np
import joblib
import json
import os
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

def analyze_training_data():
    """Analyze the distribution of training data"""
    print("🔍 ANALYZING TRAINING DATA DISTRIBUTION")
    print("=" * 50)

    data_sources = [
        ("realistic_augmented", "Realistic Augmented Data"),
        ("hand_gesture_dataset/images", "Processed Dataset"),
        ("raw_images", "Raw Generated Images")
    ]

    total_stats = defaultdict(int)

    for data_path, data_name in data_sources:
        if not os.path.exists(data_path):
            print(f"⚠️  {data_name}: Directory not found")
            continue

        print(f"\n📁 {data_name}:")

        gesture_counts = {}

        # Count samples per gesture
        for gesture in os.listdir(data_path):
            gesture_path = os.path.join(data_path, gesture)
            if os.path.isdir(gesture_path):
                # Count image files
                image_count = len([f for f in os.listdir(gesture_path)
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                gesture_counts[gesture] = image_count
                total_stats[gesture] += image_count

        if gesture_counts:
            print("   Gesture distribution:")
            for gesture, count in sorted(gesture_counts.items()):
                print(f"     {gesture.upper()}: {count} samples")

            # Check for imbalance
            max_count = max(gesture_counts.values())
            min_count = min(gesture_counts.values())
            ratio = max_count / max(min_count, 1)

            if ratio > 3:
                print(f"   HIGH IMBALANCE: {ratio:.1f}x difference between classes")
            elif ratio > 2:
                print(f"   MODERATE IMBALANCE: {ratio:.1f}x difference between classes")
            else:
                print("   BALANCED: Good class distribution")
    # Overall statistics
    if total_stats:
        print("
📊 OVERALL TRAINING DATA SUMMARY:"        print(f"   Total samples: {sum(total_stats.values())}")
        print(f"   Unique gestures: {len(total_stats)}")

        # Find most and least represented classes
        most_common = max(total_stats.items(), key=lambda x: x[1])
        least_common = min(total_stats.items(), key=lambda x: x[1])

        print(f"   Most represented: {most_common[0]} ({most_common[1]} samples)")
        print(f"   Least represented: {least_common[0]} ({least_common[1]} samples)")

        # Check for the problematic classes
        peace_count = total_stats.get('peace', 0)
        hope_count = total_stats.get('hope', 0)
        total_samples = sum(total_stats.values())

        if peace_count > 0:
            peace_percentage = (peace_count / total_samples) * 100
            print(".1f"
        if hope_count > 0:
            hope_percentage = (hope_count / total_samples) * 100
            print(".1f"
    return total_stats

def test_model_predictions():
    """Test model predictions on different gestures"""
    print("\n🧪 TESTING MODEL PREDICTIONS")
    print("=" * 50)

    # Load model
    try:
        model = joblib.load("model/simple_model.pkl")
        with open("model/simple_class_mapping.json", "r") as f:
            class_mapping = json.load(f)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    print("✅ Model loaded successfully")
    print(f"📊 Available classes: {list(class_mapping.values())}")

    # Test on different datasets
    test_datasets = [
        ("realistic_augmented", "Realistic Data"),
        ("hand_gesture_dataset/images", "Processed Data")
    ]

    prediction_stats = defaultdict(lambda: defaultdict(int))

    for data_path, data_name in test_datasets:
        if not os.path.exists(data_path):
            continue

        print(f"\n📁 Testing on {data_name}:")

        # Test each gesture
        for gesture in os.listdir(data_path):
            gesture_path = os.path.join(data_path, gesture)
            if not os.path.isdir(gesture_path):
                continue

            # Get a few sample images
            image_files = [f for f in os.listdir(gesture_path)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:3]  # Test 3 images per gesture

            if not image_files:
                continue

            gesture_predictions = []

            for img_file in image_files:
                img_path = os.path.join(gesture_path, img_file)

                try:
                    # Load and preprocess
                    img = cv2.imread(img_path)
                    if img is None:
                        continue

                    img_resized = cv2.resize(img, (64, 64))
                    img_flat = img_resized.flatten()

                    # Predict
                    prediction = model.predict([img_flat])[0]
                    predicted_gesture = class_mapping.get(str(prediction), "UNKNOWN")

                    gesture_predictions.append(predicted_gesture)
                    prediction_stats[gesture][predicted_gesture] += 1

                except Exception as e:
                    print(f"   Error processing {img_file}: {e}")

            if gesture_predictions:
                most_common = Counter(gesture_predictions).most_common(1)[0]
                accuracy = (most_common[1] / len(gesture_predictions)) * 100

                status = "✅" if accuracy >= 70 else "⚠️" if accuracy >= 50 else "❌"
                print(".1f"
    # Overall prediction analysis
    print("
📊 PREDICTION ANALYSIS:"    all_predictions = []
    for true_gesture, predictions in prediction_stats.items():
        for pred_gesture, count in predictions.items():
            all_predictions.extend([pred_gesture] * count)

    if all_predictions:
        pred_counter = Counter(all_predictions)
        total_predictions = len(all_predictions)

        print("   Overall prediction distribution:")
        for gesture, count in sorted(pred_counter.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_predictions) * 100
            print(".1f"
        # Check for bias
        most_predicted = pred_counter.most_common(1)[0]
        if most_predicted[1] / total_predictions > 0.5:
            print(f"\n⚠️  MODEL BIAS DETECTED: {most_predicted[0]} is predicted {most_predicted[1]/total_predictions:.1f} of the time")
            print("   This explains why you only see certain gestures!")

    return prediction_stats

def check_landmark_extraction():
    """Test landmark extraction functionality"""
    print("\n👋 TESTING LANDMARK EXTRACTION")
    print("=" * 50)

    try:
        import mediapipe as mp
        print("✅ MediaPipe available")

        # Test basic landmark extraction
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)

        # Create a test image (black square)
        test_img = np.zeros((224, 224, 3), dtype=np.uint8)
        test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)

        results = hands.process(test_img_rgb)

        if results.multi_hand_landmarks:
            print("⚠️  Unexpected: Landmarks detected in blank image")
        else:
            print("✅ No false positives on blank image")

        hands.close()
        print("✅ Landmark extraction working")

    except ImportError:
        print("❌ MediaPipe not available")
    except Exception as e:
        print(f"❌ Landmark extraction error: {e}")

def provide_solutions():
    """Provide specific solutions for the bias issue"""
    print("\n💡 SOLUTIONS FOR MODEL BIAS")
    print("=" * 50)

    print("🔧 IMMEDIATE FIXES:")
    print("   1. Collect more balanced training data")
    print("   2. Ensure equal samples for each gesture")
    print("   3. Use data augmentation for underrepresented classes")
    print("   4. Retrain model with balanced dataset")

    print("\n📋 STEP-BY-STEP SOLUTION:")

    print("   Step 1: Check current data distribution")
    print("   python diagnose_model_bias.py")

    print("   Step 2: Collect balanced realistic data")
    print("   python collect_realistic_data.py")
    print("   (Make sure to collect equal samples of each gesture)")

    print("   Step 3: Apply augmentation")
    print("   python scripts/augment_realistic.py")

    print("   Step 4: Retrain with balanced data")
    print("   python scripts/train_realistic.py")

    print("   Step 5: Test the improved model")
    print("   python visual_model_test.py")

    print("\n🎯 WHY THIS HAPPENS:")
    print("   • Model learns from the data it's trained on")
    print("   • If 'peace' and 'hope' have more samples, model predicts them more")
    print("   • Imbalanced data leads to biased predictions")
    print("   • Solution: Equal representation of all gestures")

def main():
    """Main diagnostic workflow"""
    print("🔧 HAND SPEAK - MODEL BIAS DIAGNOSTIC")
    print("=" * 60)
    print("Diagnosing why model only predicts 'peace' and 'hope'")
    print("=" * 60)

    # Step 1: Analyze training data
    training_stats = analyze_training_data()

    # Step 2: Test model predictions
    prediction_stats = test_model_predictions()

    # Step 3: Check landmark extraction
    check_landmark_extraction()

    # Step 4: Provide solutions
    provide_solutions()

    print("\n" + "=" * 60)
    print("🎯 SUMMARY")
    print("=" * 60)

    if training_stats:
        peace_count = training_stats.get('peace', 0)
        hope_count = training_stats.get('hope', 0)
        other_total = sum(training_stats.values()) - peace_count - hope_count

        if peace_count > other_total * 0.3 or hope_count > other_total * 0.3:
            print("✅ DIAGNOSIS: Training data imbalance detected")
            print("   The model is biased toward over-represented classes")
        else:
            print("⚠️  DIAGNOSIS: Issue may be with data quality or model training")

    print("\n🚀 Follow the solutions above to fix the bias!")
    print("💡 Start by collecting balanced training data")

if __name__ == "__main__":
    main()