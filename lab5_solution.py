"""
Lab 5: Canny Edge Detection and Haar Cascade Face Detection
Using OpenCV on Einstein.jpg
"""

import cv2
import numpy as np
import urllib.request
import os

# ──────────────────────────────────────────────
# 1. Download Einstein image and Haar Cascade
# ──────────────────────────────────────────────

def download_file(url, dest):
    if not os.path.exists(dest):
        print(f"Downloading {dest}...")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/120.0.0.0 Safari/537.36"}
        )
        with urllib.request.urlopen(req) as response:
            with open(dest, "wb") as f:
                f.write(response.read())
        print(f"  ✓ Saved to {dest}")
    else:
        print(f"  ✓ {dest} already exists")

# Einstein image — full-resolution Wikimedia Commons (public domain)
einstein_url = (
    "https://upload.wikimedia.org/wikipedia/commons/"
    "d/d3/Albert_Einstein_Head.jpg"
)

# Haar Cascade XML from OpenCV GitHub
cascade_url = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)

download_file(einstein_url, "Einstein.jpg")
download_file(cascade_url, "haarcascade_frontalface_default.xml")

# ──────────────────────────────────────────────
# 2. Load and preprocess
# ──────────────────────────────────────────────

img_color = cv2.imread("Einstein.jpg")
if img_color is None:
    raise FileNotFoundError("Could not load Einstein.jpg")

img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
print(f"Image loaded: {img_gray.shape[1]}x{img_gray.shape[0]} px (grayscale)")

# ──────────────────────────────────────────────
# 3. Canny Edge Detection
# ──────────────────────────────────────────────

# Light Gaussian blur to reduce noise before edge detection
blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)

# Experiment with three threshold pairs
threshold_configs = [
    (50,  150, "canny_50_150.jpg"),
    (100, 200, "canny_100_200.jpg"),   # ← best for typical portraits
    (30,  100, "canny_30_100.jpg"),
]

best_canny = None
for low, high, fname in threshold_configs:
    edges = cv2.Canny(blurred, low, high)
    cv2.imwrite(fname, edges)
    print(f"  ✓ Canny ({low},{high}) saved → {fname}")
    if low == 100:          # keep the mid-range result as primary output
        best_canny = edges.copy()

# ──────────────────────────────────────────────
# 4. Haar Cascade Face Detection
# ──────────────────────────────────────────────

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

if face_cascade.empty():
    raise IOError("Failed to load haarcascade_frontalface_default.xml")

# Experiment with different scaleFactor / minNeighbors settings
detection_configs = [
    (1.1, 4, "face_sf1.1_mn4.jpg"),
    (1.2, 5, "face_sf1.2_mn5.jpg"),   # ← typical robust default
    (1.3, 3, "face_sf1.3_mn3.jpg"),
]

best_face_img = None
for scale, neighbors, fname in detection_configs:
    faces = face_cascade.detectMultiScale(
        img_gray,
        scaleFactor=scale,
        minNeighbors=neighbors,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    result_img = img_color.copy()
    if len(faces) > 0:
        for (x, y, w, h) in faces:
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        print(f"  ✓ Face detection (sf={scale}, mn={neighbors}): "
              f"{len(faces)} face(s) found → {fname}")
    else:
        print(f"  ✗ Face detection (sf={scale}, mn={neighbors}): no faces found → {fname}")

    cv2.imwrite(fname, result_img)
    if scale == 1.2:
        best_face_img = result_img.copy()

# ──────────────────────────────────────────────
# 5. Save primary outputs (required deliverables)
# ──────────────────────────────────────────────

cv2.imwrite("output_canny.jpg",       best_canny)
cv2.imwrite("output_face_detect.jpg", best_face_img)
cv2.imwrite("output_original_gray.jpg", img_gray)
print("\n✓ Primary outputs saved:")
print("   output_canny.jpg        – Canny edge map")
print("   output_face_detect.jpg  – Face detection result")
print("   output_original_gray.jpg – Grayscale source image")

# ──────────────────────────────────────────────
# 6. Create side-by-side comparison image
# ──────────────────────────────────────────────

# Resize all three panels to the same height
h_target = 300
def resize_h(img, h):
    ratio = h / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * ratio), h))

panel_gray  = resize_h(img_gray, h_target)
panel_canny = resize_h(best_canny, h_target)
panel_face  = resize_h(best_face_img, h_target)

# Convert grayscale panels to BGR so hstack works
panel_gray_bgr  = cv2.cvtColor(panel_gray,  cv2.COLOR_GRAY2BGR)
panel_canny_bgr = cv2.cvtColor(panel_canny, cv2.COLOR_GRAY2BGR)

comparison = np.hstack([panel_gray_bgr, panel_canny_bgr, panel_face])

# Add labels
font     = cv2.FONT_HERSHEY_SIMPLEX
labels   = ["Original (Gray)", "Canny Edges", "Face Detection"]
widths   = [panel_gray_bgr.shape[1],
            panel_canny_bgr.shape[1],
            panel_face.shape[1]]
x_offset = 0
for label, w in zip(labels, widths):
    cv2.putText(comparison, label, (x_offset + 5, 20),
                font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    x_offset += w

cv2.imwrite("output_comparison.jpg", comparison)
print("   output_comparison.jpg   – Side-by-side comparison")

print("\nDone. All output files written to the current directory.")
