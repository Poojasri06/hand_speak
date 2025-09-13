import cv2
import os
import numpy as np

# =========================
# 🔧 CONFIGURATION
# =========================
RAW_IMAGES_FOLDER = "raw_images"
OUTPUT_BASE_FOLDER = "hand_gesture_dataset/images"

NUM_AUGMENTS_PER_IMAGE = 50  # how many augmented images per input
# =========================


def augment_image(image_path, output_dir, num_augments):
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ ERROR: Could not load image: {image_path}")
        return False

    h, w = img.shape[:2]
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(image_path))[0]

    for i in range(num_augments):
        # Random rotation (-20° to +20°)
        angle = np.random.uniform(-20, 20)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h))

        # Random brightness (0.6x to 1.4x)
        brightness = np.random.uniform(0.6, 1.4)
        bright_img = cv2.convertScaleAbs(rotated, alpha=brightness, beta=0)

        # Add slight Gaussian noise
        noise = np.random.normal(0, 8, bright_img.shape).astype(np.uint8)
        noisy = cv2.add(bright_img, noise)

        # Random horizontal flip
        if np.random.rand() > 0.5:
            noisy = cv2.flip(noisy, 1)

        # Save file
        filename = f"{output_dir}/{base_name}_aug{i}.jpg"
        cv2.imwrite(filename, noisy)

    print(f"✅ Augmented {num_augments} images for {image_path}")
    return True


# =========================
# 🚀 START AUGMENTATION
# =========================
print("🌟 Starting image augmentation for all gestures...\n")

gesture_folders = os.listdir(RAW_IMAGES_FOLDER)
success_count = 0

for gesture in gesture_folders:
    gesture_folder = os.path.join(RAW_IMAGES_FOLDER, gesture)
    if not os.path.isdir(gesture_folder):
        continue  # skip files, only process folders

    output_dir = os.path.join(OUTPUT_BASE_FOLDER, gesture)

    image_files = [f for f in os.listdir(gesture_folder) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    if not image_files:
        print(f"⚠️ No images found in {gesture_folder}")
        continue

    for img_file in image_files:
        image_path = os.path.join(gesture_folder, img_file)
        augment_image(image_path, output_dir, NUM_AUGMENTS_PER_IMAGE)

    success_count += 1

print("=" * 50)
print(f"🎉 SUCCESS! Augmented {success_count} gesture folders.")
