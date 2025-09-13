#!/usr/bin/env python3
"""
Hand Speak - Model Health Check
Comprehensive validation of gesture recognition model
"""

import cv2
import numpy as np
import joblib
import json
import os
import sys
from datetime import datetime

def print_header():
    print("=" * 60)
    print("🤟 HAND SPEAK - MODEL HEALTH CHECK")
    print("=" * 60)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

def check_model_files():
    """Check if model files exist and are valid"""
    print("🔍 Checking Model Files...")
    print("-" * 30)

    model_dir = "model"
    required_files = [
        "simple_model.pkl",
        "simple_class_mapping.json"
    ]

    all_files_exist = True

    for filename in required_files:
        filepath = os.path.join(model_dir, filename)
        if os.path.exists(filepath):
            file_size = os.path.getsize(filepath)
            print(f"✅ {filename}: {file_size} bytes")
        else:
            print(f"❌ {filename}: MISSING")
            all_files_exist = False

    if not all_files_exist:
        print("\n❌ CRITICAL: Model files missing!")
        print("   Run training first: python scripts/train_realistic.py")
        return False

    print("✅ All model files present")
    return True

def load_and_validate_model():
    """Load model and validate basic functionality"""
    print("\n🔧 Loading and Validating Model...")
    print("-" * 30)

    try:
        # Load model
        model = joblib.load("model/simple_model.pkl")
        print("✅ Model loaded successfully")

        # Load class mapping
        with open("model/simple_class_mapping.json", "r") as f:
            class_mapping = json.load(f)
        print("✅ Class mapping loaded successfully")

        # Validate class mapping structure
        if isinstance(class_mapping, dict) and len(class_mapping) > 0:
            print(f"✅ Valid class mapping with {len(class_mapping)} classes")
            print(f"   Classes: {list(class_mapping.values())}")
        else:
            print("❌ Invalid class mapping structure")
            return None, None

        # Test basic prediction
        print("\n🧪 Testing Basic Prediction...")

        # Create test input (random noise)
        test_input = np.random.rand(1, 64 * 64 * 3).astype(np.float32)

        try:
            prediction = model.predict(test_input)[0]
            predicted_class = class_mapping.get(str(prediction), "UNKNOWN")

            print("✅ Basic prediction test passed")
            print(f"   Test prediction: {predicted_class} (class {prediction})")

        except Exception as e:
            print(f"❌ Prediction test failed: {e}")
            return None, None

        return model, class_mapping

    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return None, None

def test_on_sample_images(model, class_mapping):
    """Test model on sample images from dataset"""
    print("\n🖼️  Testing on Sample Images...")
    print("-" * 30)

    test_dirs = [
        "hand_gesture_dataset/images",
        "realistic_augmented"
    ]

    total_tests = 0
    total_correct = 0

    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            print(f"⚠️  Test directory not found: {test_dir}")
            continue

        print(f"\n📁 Testing {test_dir}:")

        # Get gesture directories
        gesture_dirs = [d for d in os.listdir(test_dir)
                       if os.path.isdir(os.path.join(test_dir, d))]

        for gesture in gesture_dirs[:3]:  # Test first 3 gestures
            gesture_path = os.path.join(test_dir, gesture)
            image_files = [f for f in os.listdir(gesture_path)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:2]  # Test 2 images per gesture

            if not image_files:
                continue

            gesture_correct = 0
            gesture_total = len(image_files)

            for img_file in image_files:
                img_path = os.path.join(gesture_path, img_file)

                try:
                    # Load and preprocess image
                    img = cv2.imread(img_path)
                    if img is None:
                        continue

                    img_resized = cv2.resize(img, (64, 64))
                    img_flat = img_resized.flatten()

                    # Make prediction
                    prediction = model.predict([img_flat])[0]
                    predicted_gesture = class_mapping.get(str(prediction), "UNKNOWN")

                    # Check accuracy
                    is_correct = predicted_gesture == gesture
                    if is_correct:
                        gesture_correct += 1
                        total_correct += 1

                    total_tests += 1

                except Exception as e:
                    print(f"   ❌ Error processing {img_file}: {e}")

            if gesture_total > 0:
                accuracy = (gesture_correct / gesture_total * 100)
                status = "GOOD" if accuracy >= 70 else "FAIR" if accuracy >= 50 else "POOR"
                print(".1f")

    if total_tests > 0:
        overall_accuracy = (total_correct / total_tests * 100)
        print("
📊 Overall Test Results:"        print(".1f")
        print(f"   Total predictions: {total_tests}")
        print(f"   Correct predictions: {total_correct}")

        if overall_accuracy >= 80:
            print("   🎯 EXCELLENT: Model performing very well!")
        elif overall_accuracy >= 60:
            print("   ✅ GOOD: Model working adequately")
        elif overall_accuracy >= 40:
            print("   ⚠️  FAIR: Model needs improvement")
        else:
            print("   ❌ POOR: Model needs retraining")

        return overall_accuracy >= 40  # Basic functionality check

    return False

def check_dependencies():
    """Check if required dependencies are available"""
    print("\n📦 Checking Dependencies...")
    print("-" * 30)

    required_modules = [
        'cv2', 'numpy', 'joblib', 'json', 'os'
    ]

    missing_modules = []

    for module in required_modules:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module}")
            missing_modules.append(module)

    if missing_modules:
        print(f"\n⚠️  Missing modules: {missing_modules}")
        print("   Install with: pip install opencv-python numpy scikit-learn")
        return False

    print("✅ All dependencies available")
    return True

def generate_health_report(model_status, accuracy_score):
    """Generate comprehensive health report"""
    print("\n" + "=" * 60)
    print("📋 MODEL HEALTH REPORT")
    print("=" * 60)

    report = {
        "timestamp": datetime.now().isoformat(),
        "model_status": "HEALTHY" if model_status else "UNHEALTHY",
        "accuracy_score": accuracy_score,
        "recommendations": []
    }

    if not model_status:
        report["recommendations"].append("Model files are missing or corrupted")
        report["recommendations"].append("Run training: python scripts/train_realistic.py")

    if accuracy_score is not None:
        if accuracy_score < 50:
            report["recommendations"].append("Model accuracy is low - consider retraining")
            report["recommendations"].append("Collect more diverse training data")
        elif accuracy_score < 70:
            report["recommendations"].append("Model accuracy could be improved")
            report["recommendations"].append("Try realistic data augmentation")

    # Save report
    try:
        with open("model_health_report.json", "w") as f:
            json.dump(report, f, indent=2)
        print("✅ Health report saved: model_health_report.json")
    except Exception as e:
        print(f"⚠️  Could not save report: {e}")

    return report

def main():
    """Main health check workflow"""
    print_header()

    # Step 1: Check dependencies
    deps_ok = check_dependencies()

    # Step 2: Check model files
    files_ok = check_model_files()

    if not files_ok:
        print("\n❌ HEALTH CHECK FAILED: Model files missing")
        generate_health_report(False, None)
        sys.exit(1)

    # Step 3: Load and validate model
    model, class_mapping = load_and_validate_model()

    if model is None:
        print("\n❌ HEALTH CHECK FAILED: Model loading failed")
        generate_health_report(False, None)
        sys.exit(1)

    # Step 4: Test on sample images
    test_passed = test_on_sample_images(model, class_mapping)

    # Step 5: Generate final report
    accuracy = None
    if hasattr(model, '_test_accuracy'):
        accuracy = model._test_accuracy

    report = generate_health_report(test_passed, accuracy)

    # Final status
    print("
🏁 FINAL STATUS:"    if test_passed:
        print("✅ MODEL IS HEALTHY AND WORKING!")
        print("   Ready for gesture recognition tasks")
    else:
        print("❌ MODEL NEEDS ATTENTION")
        print("   Check recommendations above")

    print("
💡 Quick Test Commands:"    print("   python main.py                    # Test with webcam")
    print("   python test_gestures.py          # Test on dataset")
    print("   streamlit run streamlit_app.py   # Full web interface")

if __name__ == "__main__":
    main()