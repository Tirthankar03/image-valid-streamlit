import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(layout="wide")
st.title("Improved Glare Detection Visualization")

# ===================== IMAGE UPLOAD =====================
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:
    st.info("Upload an image to start")
    st.stop()

# Read image
image = Image.open(uploaded_file).convert("RGB")
img = np.array(image)
img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# ===================== SIDEBAR CONTROLS =====================
st.sidebar.header("Parameters")

brightness_thresh = st.sidebar.slider(
    "Brightness Threshold",
    200, 255, 240
)

sat_thresh = st.sidebar.slider(
    "Saturation Threshold",
    0, 50, 25
)

texture_thresh = st.sidebar.slider(
    "Texture Threshold (Laplacian)",
    0, 20, 10
)

min_area_pct = st.sidebar.slider(
    "Min Blob Area (%)",
    0, 10, 1
)

dilation_iterations = st.sidebar.slider(
    "Dilation Iterations",
    0, 5, 1
)

glare_ratio_thresh = st.sidebar.slider(
    "Glare Ratio Threshold (%)",
    0, 10, 2
)

# ===================== PROCESSING =====================
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, s, v = cv2.split(hsv)

bright = v > brightness_thresh

lap = cv2.Laplacian(gray, cv2.CV_64F)
low_texture = np.abs(lap) < texture_thresh

low_sat = s < sat_thresh

glare_mask = bright & low_texture & low_sat

kernel = np.ones((5, 5), np.uint8)
dilated = cv2.dilate(
    glare_mask.astype(np.uint8) * 255,
    kernel,
    iterations=dilation_iterations
)

num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
    dilated, connectivity=8
)

img_area = img.shape[0] * img.shape[1]
glare_area = 0

for i in range(1, num_labels):
    area = stats[i, cv2.CC_STAT_AREA]
    if area > (min_area_pct / 100.0) * img_area:
        glare_area += area

glare_ratio = (glare_area / img_area) * 100
glare_detected = glare_ratio > glare_ratio_thresh

# Contours
contour_img = img.copy()
contours, _ = cv2.findContours(
    dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)
cv2.drawContours(contour_img, contours, -1, (0, 0, 255), 2)

# ===================== DISPLAY HELPERS =====================
def to_rgb(x):
    if len(x.shape) == 2:
        x = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)

# ===================== DISPLAY GRID =====================
col1, col2, col3 = st.columns(3)
col1.image(to_rgb(img), caption="Original")
col2.image(to_rgb(bright.astype(np.uint8) * 255), caption="Bright Mask")
col3.image(to_rgb(low_sat.astype(np.uint8) * 255), caption="Low Saturation")

col4, col5, col6 = st.columns(3)
col4.image(to_rgb(low_texture.astype(np.uint8) * 255), caption="Low Texture")
col5.image(to_rgb(glare_mask.astype(np.uint8) * 255), caption="Glare Mask")
col6.image(to_rgb(dilated), caption="Dilated Mask")

st.image(to_rgb(contour_img), caption="Detected Glare Contours")

# ===================== RESULT =====================
if glare_detected:
    st.error(f"⚠️ Glare Detected — Ratio: {glare_ratio:.2f}%")
else:
    st.success(f"✅ No Glare — Ratio: {glare_ratio:.2f}%")
