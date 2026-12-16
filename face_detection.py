import cv2
import numpy as np

# Haar cascade face detector (comes with opencv, no extra download)
_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if _cascade.empty():
    raise RuntimeError("Could not load the Haar cascade file")


def detect_faces(img_rgb, min_size=48):
    """Takes an RGB numpy image, returns a list of (x, y, w, h) boxes."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)  # helps with bad lighting
    faces = _cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
    return [tuple(int(v) for v in f) for f in faces]


def crop_face(img_rgb, box, margin=0.1):
    """Crops one face with a small margin around it (kept inside the image)."""
    x, y, w, h = box
    img_h, img_w = img_rgb.shape[:2]
    pad = int(margin * w)
    x1, y1 = max(x - pad, 0), max(y - pad, 0)
    x2, y2 = min(x + w + pad, img_w), min(y + h + pad, img_h)
    return img_rgb[y1:y2, x1:x2]


def draw_boxes(img_rgb, boxes, labels=None):
    """Draws a green box (and an optional text label) on a copy of the image."""
    out = img_rgb.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if labels is not None:
            cv2.putText(out, labels[i], (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return out
