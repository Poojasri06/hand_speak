#!/usr/bin/env python3
"""
Simple diagnosis for model bias issue
"""

import os
from collections import defaultdict

print("MODEL BIAS DIAGNOSIS")
print("=" * 40)

# Check training data distribution
print("\nChecking training data distribution...")

data_dirs = [
    "realistic_augmented",
    "hand_gesture_dataset/images",
    "raw_images"
]

total_stats = defaultdict(int)

for data_dir in data_dirs:
    if os.path.exists(data_dir):
        print(f"\n{data_dir}:")
        for gesture in os.listdir(data_dir):
            gesture_path = os.path.join(data_dir, gesture)
            if os.path.isdir(gesture_path):
                count = len([f for f in os.listdir(gesture_path) if f.endswith('.jpg')])
                total_stats[gesture] += count
                print(f"  {gesture}: {count} samples")

print("\nOVERALL DISTRIBUTION:")
for gesture, count in sorted(total_stats.items()):
    print(f"  {gesture}: {count} samples")

# Check for bias
peace_count = total_stats.get('peace', 0)
hope_count = total_stats.get('hope', 0)
total = sum(total_stats.values())

print("\nBIAS ANALYSIS:")
if total > 0:
    peace_pct = (peace_count / total) * 100
    hope_pct = (hope_count / total) * 100

    print(".1f")
    print(".1f")
    if peace_pct > 30 or hope_pct > 30:
        print("\nFOUND THE PROBLEM!")
        print("Your training data is imbalanced.")
        print("The model learned to predict 'peace' and 'hope' more because they have more training samples.")

print("
SOLUTION:"print("1. Collect balanced data: python collect_realistic_data.py")
print("2. Make sure each gesture has similar number of samples")
print("3. Retrain: python scripts/train_realistic.py")
print("4. Test: python visual_model_test.py")