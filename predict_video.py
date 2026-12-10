
import cv2
import numpy as np
import joblib
import onnxruntime as ort
import gc

from pathlib import Path
from skimage.feature import local_binary_pattern


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

project_dir = Path(__file__).resolve().parent

onnx_path = project_dir / "models" / "efficientnet_features.onnx"

classifier_path = project_dir / "models" / "combined_classifier.pkl"

cv2.setNumThreads(1)


# ==========================================
# MODEL VARIABLES
# ==========================================

session = None
classifier = None


# ==========================================
# LOAD MODELS
# ==========================================

def load_models():

    global session, classifier

    if session is None:

        print("Loading EfficientNet ONNX model...")

        options = ort.SessionOptions()

        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

    if classifier is None:

        print("Loading combined classifier...")

        classifier = joblib.load(classifier_path)

    print("ONNX Deepfake Detection Model Loaded!")


# ==========================================
# IMAGE NORMALIZATION
# ==========================================

mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)


# ==========================================
# VIDEO PREDICTION
# ==========================================

def predict_video(video_path):

    load_models()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        raise ValueError("Cannot open video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        raise ValueError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        min(10, total_frames),
        dtype=int
    )

    efficientnet_sum = None
    lbp_sum = None

    frame_count = 0

    try:

        for frame_index in frame_indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            )

            success, frame = cap.read()

            if not success:
                continue

            # Resize frame
            frame = cv2.resize(
                frame,
                (224, 224)
            )

            # BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Normalize image
            image = rgb_frame.astype(
                np.float32
            ) / 255.0

            image = (image - mean) / std

            # Convert HWC to NCHW
            image = np.transpose(
                image,
                (2, 0, 1)
            )

            image = np.expand_dims(
                image,
                axis=0
            )

            image = np.ascontiguousarray(
                image,
                dtype=np.float32
            )

            # ONNX feature extraction
            features = session.run(
                ["features"],
                {"input": image}
            )[0].reshape(-1)

            if efficientnet_sum is None:

                efficientnet_sum = features.copy()

            else:

                efficientnet_sum += features

            # LBP feature extraction
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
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

            histogram = histogram.astype(
                "float32"
            )

            histogram /= histogram.sum() + 1e-7

            if lbp_sum is None:

                lbp_sum = histogram.copy()

            else:

                lbp_sum += histogram

            frame_count += 1

            # Release temporary data
            del frame
            del rgb_frame
            del image
            del features
            del gray
            del lbp
            del histogram

    finally:

        cap.release()

    if frame_count == 0:

        raise ValueError("No usable frames found.")

    # ======================================
    # AVERAGE FEATURES
    # ======================================

    average_efficientnet = (
        efficientnet_sum / frame_count
    )

    average_lbp = (
        lbp_sum / frame_count
    )

    # ======================================
    # COMBINE FEATURES
    # ======================================

    combined_features = np.concatenate([
        average_efficientnet,
        average_lbp
    ]).reshape(1, -1)

    # ======================================
    # CLASSIFICATION
    # ======================================

    probabilities = classifier.predict_proba(
        combined_features
    )[0]

    fake_index = list(
        classifier.classes_
    ).index(0)

    real_index = list(
        classifier.classes_
    ).index(1)

    fake_score = float(
        probabilities[fake_index]
    )

    real_score = float(
        probabilities[real_index]
    )

    prediction = (
        "FAKE"
        if fake_score >= real_score
        else "REAL"
    )

    confidence = max(
        fake_score,
        real_score
    ) * 100

    result = {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_score": round(fake_score * 100, 2),
        "real_score": round(real_score * 100, 2),
        "frames": frame_count
    }

    # Release temporary arrays
    del efficientnet_sum
    del lbp_sum
    del average_efficientnet
    del average_lbp
    del combined_features

    gc.collect()

    return result
