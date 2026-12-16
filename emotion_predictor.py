from PIL import Image
from transformers import pipeline
from face_detection import detect_faces, crop_face, draw_boxes

# the model uses its own label names, so we map them to our 7 classes
ALIASES = {"anger": "angry", "happiness": "happy", "sadness": "sad",
           "surprised": "surprise", "disgusted": "disgust", "fearful": "fear"}


def load_model(path="emotion_model", device=-1):
    # device=-1 means CPU, device=0 means the first GPU (Colab)
    return pipeline("image-classification", model=path, device=device)


def predict_emotion(clf, face_rgb):
    """Takes a cropped face, returns (emotion, confidence, all_scores)."""
    results = clf(Image.fromarray(face_rgb), top_k=7)
    scores = {}
    for r in results:
        name = r["label"].lower()
        scores[ALIASES.get(name, name)] = r["score"]
    top = max(scores, key=scores.get)
    return top, scores[top], scores


def analyze_image(clf, img_rgb):
    """Detect faces, predict the emotion of each one, draw boxes with labels."""
    boxes = detect_faces(img_rgb)
    results = []
    labels = []
    for box in boxes:
        face = crop_face(img_rgb, box)
        emotion, conf, scores = predict_emotion(clf, face)
        results.append({"emotion": emotion, "confidence": conf, "scores": scores})
        labels.append(f"{emotion} {conf * 100:.0f}%")
    annotated = draw_boxes(img_rgb, boxes, labels)
    return annotated, results
