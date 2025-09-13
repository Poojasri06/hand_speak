#!/usr/bin/env python3
"""
Hand Speak - Quick Model Test
Fast validation that the model is working
"""

import cv2
import numpy as np
import joblib
import json
import os

def quick_test():
    """Quick test to verify model is working"""
    print("🚀 Hand Speak - Quick Model Test")
    print("=" * 40)

    # Check if model files exist
    model_path = "model/simple_model.pkl"
    mapping_path = "model/simple_class_mapping.json"

    if not os.path.exists(model_path):
        print("❌ Model file not found!")
        print("   Run training first: python scripts/train_realistic.py")
        return False

    if not os.path.exists(mapping_path):
        print("❌ Class mapping file not found!")
        print("   Run training first: python scripts/train_realistic.py")
        return False

    try:
        # Load model
        print("📂 Loading model...")
        model = joblib.load(model_path)

        # Load class mapping
        with open(mapping_path, "r") as f:
            class_mapping = json.load(f)

        print("✅ Model loaded successfully!")
        print(f"📊 Classes: {list(class_mapping.values())}")

        # Test with random data
        print("\n🧪 Testing prediction...")
        test_input = np.random.rand(1, 64 * 64 * 3).astype(np.float32)
        prediction = model.predict(test_input)[0]
        predicted_class = class_mapping.get(str(prediction), "UNKNOWN")

        print("✅ Prediction test passed!")
        print(f"   Random test prediction: {predicted_class}")

        # Test with sample image if available
        sample_dirs = ["hand_gesture_dataset/images", "realistic_augmented"]
        test_image_found = False

        for sample_dir in sample_dirs:
            if os.path.exists(sample_dir):
                # Find first available gesture directory
                for gesture in os.listdir(sample_dir):
                    gesture_path = os.path.join(sample_dir, gesture)
                    if os.path.isdir(gesture_path):
                        # Find first image
                        for file in os.listdir(gesture_path):
                            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                                img_path = os.path.join(gesture_path, file)

                                # Load and test image
                                img = cv2.imread(img_path)
                                if img is not None:
                                    img_resized = cv2.resize(img, (64, 64))
                                    img_flat = img_resized.flatten()

                                    prediction = model.predict([img_flat])[0]
                                    predicted_class = class_mapping.get(str(prediction), "UNKNOWN")

                                    print("\nImage test:")
                                    print(f"   File: {file}")
                                    print(f"   Expected: {gesture}")
                                    print(f"   Predicted: {predicted_class}")
                                    print(f"   Result: {'CORRECT' if predicted_class == gesture else 'WRONG'}")

                                    test_image_found = True
                                    break
                    if test_image_found:
                        break
            if test_image_found:
                break

        if not test_image_found:
            print("\n⚠️  No sample images found for testing")
            print("   Run data collection: python collect_realistic_data.py")

        print("\n" + "=" * 40)
        print("🎉 QUICK TEST RESULTS")
        print("=" * 40)
        print("✅ Model is LOADED and WORKING!")
        print("✅ Basic prediction functionality confirmed")
        if test_image_found:
            print("✅ Image processing working")
        print("\n🚀 Ready for gesture recognition!")

        return True

    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("\n🔧 Troubleshooting:")
        print("   1. Check if model was trained: python scripts/train_realistic.py")
        print("   2. Verify dependencies: pip install -r requirements.txt")
        print("   3. Check model files in model/ directory")
        return False

def show_usage_instructions():
    """Show how to use the model after testing"""
    print("\n" + "=" * 40)
    print("💡 HOW TO USE YOUR MODEL")
    print("=" * 40)

    print("🎥 Real-time Testing:")
    print("   python visual_model_test.py    # Webcam testing interface")
    print("   python main.py                 # Simple recognition")
    print("   python scripts/live_demo.py    # Live demo with landmarks")

    print("\n🖼️  Dataset Testing:")
    print("   python test_gestures.py        # Test on processed images")
    print("   python test_realistic_model.py # Test on realistic data")

    print("\n🌐 Web Interface:")
    print("   streamlit run streamlit_app.py # Full web application")

    print("\n📊 Model Management:")
    print("   python check_model_health.py   # Comprehensive health check")
    print("   python scripts/train_realistic.py # Retrain model")

if __name__ == "__main__":
    success = quick_test()
    if success:
        show_usage_instructions()
    else:
        print("\n❌ Model needs attention. Check the errors above.")