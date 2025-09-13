import json
import os

print("Checking model files...")

# Check if model file exists
model_path = "model/gesture_model.h5"
if os.path.exists(model_path):
    print(f"OK Model file exists: {model_path}")
    print(f"File size: {os.path.getsize(model_path)} bytes")
else:
    print(f"ERROR Model file not found: {model_path}")

# Check class mapping
mapping_path = "model/class_mapping.json"
if os.path.exists(mapping_path):
    with open(mapping_path, "r") as f:
        mapping = json.load(f)
    print(f"OK Class mapping loaded: {len(mapping)} classes")
    print("Classes:", list(mapping.values()))

    # Check if "hope" is in the mapping
    hope_found = False
    for idx, cls in mapping.items():
        if cls == "hope":
            print(f"OK 'hope' found at index {idx}")
            hope_found = True
            break

    if not hope_found:
        print("ERROR 'hope' not found in class mapping")
else:
    print(f"ERROR Class mapping not found: {mapping_path}")

print("\nModel check complete!")