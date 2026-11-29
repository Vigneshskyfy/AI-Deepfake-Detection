
import cv2
import torch
import torch.nn as nn
import numpy as np
import joblib

from pathlib import Path
from torchvision import models, transforms
from skimage.feature import local_binary_pattern


project_dir = Path(__file__).resolve().parent
device = torch.device("cpu")

model = None
classifier = None

def load_models():
    global model, classifier

    if model is None:
        model_path = project_dir / "models" / "deepfake_efficientnet_b0.pth"

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, 2
        )

        model.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)
        )

        model.eval()

    if classifier is None:
        classifier_path = project_dir / "models" / "combined_classifier.pkl"
        classifier = joblib.load(classifier_path)

# Image preprocessing
image_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def predict_video(video_path):

    load_models()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Cannot open video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0, total_frames - 1,
        min(10, total_frames),
        dtype=int
    )

    efficientnet_features = []
    lbp_features = []

    try:
        for frame_index in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.resize(frame, (224, 224))

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            image_tensor = image_transform(rgb_frame)
            image_tensor = image_tensor.unsqueeze(0).to(device)

            with torch.no_grad():
                features = model.features(image_tensor)
                features = model.avgpool(features)
                features = torch.flatten(features, 1)

            efficientnet_features.append(
                features.cpu().numpy().flatten()
            )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            lbp = local_binary_pattern(
                gray, P=8, R=1, method="uniform"
            )

            histogram, _ = np.histogram(
                lbp.ravel(),
                bins=np.arange(0, 11),
                range=(0, 10)
            )

            histogram = histogram.astype("float32")
            histogram /= histogram.sum() + 1e-7

            lbp_features.append(histogram)

    finally:
        cap.release()

    if not efficientnet_features:
        raise ValueError("No usable frames found.")

    average_efficientnet = np.mean(
        efficientnet_features, axis=0
    )

    average_lbp = np.mean(
        lbp_features, axis=0
    )

    combined_features = np.concatenate([
        average_efficientnet,
        average_lbp
    ]).reshape(1, -1)

    probabilities = classifier.predict_proba(combined_features)[0]

    fake_index = list(classifier.classes_).index(0)
    real_index = list(classifier.classes_).index(1)

    fake_score = float(probabilities[fake_index])
    real_score = float(probabilities[real_index])

    prediction = "FAKE" if fake_score >= real_score else "REAL"

    confidence = max(fake_score, real_score) * 100

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_score": round(fake_score * 100, 2),
        "real_score": round(real_score * 100, 2),
        "frames": len(efficientnet_features)
    }


print("Combined Deepfake Detection Model Loaded!")
