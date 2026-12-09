
import cv2
import torch
import torch.nn as nn
import numpy as np
import joblib
import gc

from pathlib import Path
from torchvision import models, transforms
from skimage.feature import local_binary_pattern

# Project configuration
project_dir = Path(__file__).resolve().parent
device = torch.device("cpu")

model_path = project_dir / "models" / "deepfake_efficientnet_b0.pth"
classifier_path = project_dir / "models" / "combined_classifier.pkl"

# Reduce CPU thread usage
torch.set_num_threads(1)
cv2.setNumThreads(1)

# Models are loaded only when needed
model = None
classifier = None


def load_models():
    global model, classifier

    if model is None:
        print("Loading EfficientNet model...")

        loaded_model = models.efficientnet_b0(weights=None)

        loaded_model.classifier[1] = nn.Linear(
            loaded_model.classifier[1].in_features, 2
        )

        # Memory-mapped checkpoint loading
        state_dict = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
            mmap=True
        )

        loaded_model.load_state_dict(state_dict)
        loaded_model.eval()

        model = loaded_model

        del state_dict
        gc.collect()

    if classifier is None:
        print("Loading combined classifier...")

        classifier = joblib.load(classifier_path)

        gc.collect()

    print("Combined Deepfake Detection Model Loaded!")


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
        0,
        total_frames - 1,
        min(10, total_frames),
        dtype=int
    )

    # Running sums instead of storing all frame features
    efficientnet_sum = None
    lbp_sum = None
    frame_count = 0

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
            image_tensor = image_tensor.unsqueeze(0)

            # EfficientNet feature extraction
            with torch.inference_mode():

                features = model.features(image_tensor)
                features = model.avgpool(features)
                features = torch.flatten(features, 1)

                feature_array = features.squeeze(0).numpy()

            if efficientnet_sum is None:
                efficientnet_sum = feature_array.copy()
            else:
                efficientnet_sum += feature_array

            # LBP feature extraction
            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            lbp = local_binary_pattern(
                gray,
                P=8,
                R=1,
                method="uniform"
            )

            histogram, _ = np.histogram(
                lbp.ravel(),
                bins=np.arange(0, 11),
                range=(0, 10)
            )

            histogram = histogram.astype("float32")
            histogram /= histogram.sum() + 1e-7

            if lbp_sum is None:
                lbp_sum = histogram.copy()
            else:
                lbp_sum += histogram

            frame_count += 1

            # Release temporary frame data
            del frame
            del rgb_frame
            del image_tensor
            del features
            del feature_array
            del gray
            del lbp
            del histogram

    finally:
        cap.release()

    if frame_count == 0:
        raise ValueError("No usable frames found.")

    # Average features
    average_efficientnet = efficientnet_sum / frame_count
    average_lbp = lbp_sum / frame_count

    # Combine EfficientNet + LBP
    combined_features = np.concatenate([
        average_efficientnet,
        average_lbp
    ]).reshape(1, -1)

    # Final classification
    probabilities = classifier.predict_proba(
        combined_features
    )[0]

    fake_index = list(classifier.classes_).index(0)
    real_index = list(classifier.classes_).index(1)

    fake_score = float(probabilities[fake_index])
    real_score = float(probabilities[real_index])

    prediction = (
        "FAKE" if fake_score >= real_score else "REAL"
    )

    confidence = max(fake_score, real_score) * 100

    result = {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_score": round(fake_score * 100, 2),
        "real_score": round(real_score * 100, 2),
        "frames": frame_count
    }

    # Release temporary feature arrays
    del efficientnet_sum
    del lbp_sum
    del average_efficientnet
    del average_lbp
    del combined_features

    gc.collect()

    return result
