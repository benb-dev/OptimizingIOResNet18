import os
import cv2
import numpy as np


def save_patch_worker(args):
    sample, output_base, patch_size = args
    try:
        img_path = os.path.abspath(sample['img_path'])

        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

        if img is None:
            return f"Error: Could not read {os.path.basename(img_path)}"

        # FIX FOR CV_16S (Signed 16-bit) ---
        if img.dtype == np.int16:
            # Shift values to be positive, then scale to 0-255
            # Signed 16-bit ranges from -32768 to 32767
            img = img.astype(np.float32)
            img = (img - img.min()) / (img.max() - img.min() + 1e-5) * 255
            img = img.astype(np.uint8)
        elif img.dtype == np.uint16:
            img = (img / 256).astype(np.uint8)

        # Ensure it's 3-channel (BGR)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = img[:, :, :3]

        y, x = sample['center']
        half = patch_size // 2
        h, w = img.shape[:2]

        # Boundary-safe cropping
        y1, y2 = max(0, y - half), min(h, y + half)
        x1, x2 = max(0, x - half), min(w, x + half)
        patch = img[y1:y2, x1:x2]

        if patch.size == 0:
            return "Error: Empty Patch"

        # Resize for consistent model input
        if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
            patch = cv2.resize(patch, (patch_size, patch_size))

        # Organized by class folders
        label_dir = os.path.join(output_base, f"class_{sample['label']}")
        os.makedirs(label_dir, exist_ok=True)

        filename = f"{os.path.basename(img_path)}_{y}_{x}.png"
        save_path = os.path.join(label_dir, filename)

        # Write PNG (fastest compression)
        success = cv2.imwrite(save_path, patch, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        return "Success" if success else "Error: Write Failed"

    except Exception as e:
        return f"Exception: {str(e)}"