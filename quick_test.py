import os
import cv2
import numpy as np
import joblib
import json

print('Testing simple model...')

# Load simple model
model = joblib.load('model/simple_model.pkl')
with open('model/simple_class_mapping.json') as f:
    index_to_class = json.load(f)

print('Model loaded successfully')
print('Classes:', list(index_to_class.values()))

# Test on sample images
test_dir = 'hand_gesture_dataset/images'
results = []

for gesture in sorted(os.listdir(test_dir))[:5]:  # Test first 5 gestures
    gesture_dir = os.path.join(test_dir, gesture)
    if os.path.exists(gesture_dir):
        images = [f for f in os.listdir(gesture_dir) if f.endswith('.jpg')][:3]  # Test 3 images per gesture

        for img_file in images:
            img_path = os.path.join(gesture_dir, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64)).flatten()
                pred = model.predict([img])[0]
                predicted = index_to_class[str(pred)]
                correct = predicted == gesture
                results.append(correct)
                print(f'{gesture:10} -> {predicted:10}: {"Correct" if correct else "Wrong"}')

accuracy = sum(results) / len(results) if results else 0
print(f'\nSimple model accuracy: {accuracy:.3f} ({sum(results)}/{len(results)} correct)')

if accuracy > 0.7:
    print('✅ Simple model works well!')
elif accuracy > 0.5:
    print('⚠️ Simple model is acceptable')
else:
    print('❌ Simple model needs improvement')