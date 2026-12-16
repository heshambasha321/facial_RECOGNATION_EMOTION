Facial Expression Recognition

A Streamlit app that detects faces in an image (upload or webcam) and predicts the emotion of each face: angry, disgust, fear, happy, neutral, sad or surprise.

How it works
Face detection: OpenCV Haar cascade finds the faces and crops them (face_detection.py).
Emotion prediction: each cropped face is classified by a pretrained Vision Transformer, trpakov/vit-face-expression from Hugging Face (emotion_predictor.py).
App: Streamlit shows the image with boxes, the predicted emotion, the confidence and a probability chart (app.py).
Project structure
emotion_project/
├── emotion_model/          # saved model (config.json, model.safetensors, preprocessor_config.json)
├── face_detection.py       # face detection, cropping, drawing boxes
├── emotion_predictor.py    # loads the model and predicts emotions
├── app.py                  # Streamlit app
├── requirements.txt
└── README.md
Setup (Windows)

Open a terminal in the project folder and run:

python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
Run
.\venv\Scripts\python -m streamlit run app.py

The app opens at http://localhost:8501.

Usage
Upload image tab: choose a jpg or png photo with a clear face.
Webcam tab: take a picture with your camera.

The app draws a green box around each face with the emotion and confidence, and shows a bar chart of all class probabilities.

Dataset and evaluation
Dataset: FER2013 (48x48 grayscale faces, 7 emotion classes).
Baseline: DeepFace emotion model.
Final model: trpakov/vit-face-expression, used without fine-tuning.
Model	Accuracy	Macro F1	Test images
DeepFace (baseline)	0.582	0.528	500
trpakov/vit-face-expression	0.74	0.74	500
Known limitations
The Haar cascade detector can miss tilted or partly hidden faces and faces in poor light.
The model was trained on small FER-style images, so accuracy drops on photos with strong shadows or side angles.
FER2013 labels are noisy, so even strong models do not reach very high accuracy.
Disgust has very few examples in FER2013, so it is the weakest class.
Troubleshooting
module 'cv2' has no attribute 'CascadeClassifier': OpenCV 5 was installed. Install OpenCV 4 with pip install "opencv-python-headless<5".
No module named 'face_detection': make sure all .py files are in the same folder as app.py.
Model not found: the emotion_model folder must contain config.json, model.safetensors and preprocessor_config.json directly inside it.