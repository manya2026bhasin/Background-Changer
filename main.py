import cv2
import numpy as np
import mediapipe as mp
import os

# ---------------- Settings ----------------
W, H = 640, 480  # webcam resolution
BACKGROUND_FOLDER = "backgrounds"  # folder containing background images
THUMBNAIL_SIZE = (120, 80)  # width, height of thumbnail
# ------------------------------------------

# Load background images
bg_images = []
bg_names = []
for filename in os.listdir(BACKGROUND_FOLDER):
    if filename.endswith((".jpg", ".png")):
        img = cv2.imread(os.path.join(BACKGROUND_FOLDER, filename))
        img = cv2.resize(img, (W, H))
        bg_images.append(img)
        bg_names.append(filename)

selected_bg_index = 0  # default background

# Mouse callback to select background
def select_bg(event, x, y, flags, param):
    global selected_bg_index
    if event == cv2.EVENT_LBUTTONDOWN:
        for i, rect in enumerate(thumbnail_positions):
            x1, y1, x2, y2 = rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_bg_index = i
                break

# Initialize MediaPipe Selfie Segmentation
mp_selfie = mp.solutions.selfie_segmentation
seg = mp_selfie.SelfieSegmentation(model_selection=1)

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

# Precompute thumbnail positions
thumbnail_positions = []
x_offset = 10
y_offset = 10
for i in range(len(bg_images)):
    x1, y1 = x_offset, y_offset
    x2, y2 = x1 + THUMBNAIL_SIZE[0], y1 + THUMBNAIL_SIZE[1]
    thumbnail_positions.append((x1, y1, x2, y2))
    x_offset += THUMBNAIL_SIZE[0] + 10

cv2.namedWindow("Background Selector")
cv2.setMouseCallback("Background Selector", select_bg)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    
    # ---------- Segmentation ----------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = seg.process(rgb)
    mask = result.segmentation_mask
    mask = cv2.threshold(mask, 0.5, 1, cv2.THRESH_BINARY)[1]
    mask = mask.astype(np.uint8)

    # Resize background to frame size
    bg = bg_images[selected_bg_index]
    
    # Apply mask to blend
    fg = cv2.bitwise_and(frame, frame, mask=mask)
    bg_mask = cv2.bitwise_and(bg, bg, mask=1 - mask)
    combined = cv2.add(fg, bg_mask)
    
    # ---------- Draw Thumbnails ----------
    display = combined.copy()
    for i, thumb in enumerate(bg_images):
        thumb_resized = cv2.resize(thumb, THUMBNAIL_SIZE)
        x1, y1, x2, y2 = thumbnail_positions[i]
        display[y1:y2, x1:x2] = thumb_resized
        # Highlight selected thumbnail
        if i == selected_bg_index:
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    cv2.imshow("Background Selector", display)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
