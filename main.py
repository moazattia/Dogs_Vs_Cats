"""
Dogs vs Cats Classification API
================================
A FastAPI application that serves a pre-trained EfficientNetB0 model
for classifying images as either 'cats' or 'dogs'.

Model: EfficientNetB0 (transfer learning) — trained on a subset of the Kaggle Dogs vs Cats dataset.
Input: Image file (JPEG/PNG) — resized to 150x150 internally.
Output: JSON with predicted label and confidence score.
"""

import io
from contextlib import asynccontextmanager

import joblib
import numpy as np
from PIL import Image
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ──────────────────────────────────────────────
# Global references — populated once at startup
# ──────────────────────────────────────────────
MODEL = None
IDX2LABEL = None

# Constants matching the training configuration
IMAGE_SIZE = (150, 150)  # Same target_size used during training
MODEL_PATH = "src/assets/model.keras"
IDX2LABEL_PATH = "src/assets/idx2label.joblib"


# ──────────────────────────────────────────────
# Lifespan: load model & label map once on startup
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load heavy resources (model + label mapping) once when the server starts,
    and release them when the server shuts down.
    Using lifespan instead of deprecated @app.on_event decorators.
    """
    global MODEL, IDX2LABEL

    # Rebuild the exact same model architecture used during training.
    # We use weights=None instead of "imagenet" because Keras 3.x has a bug
    # where EfficientNetB0 imagenet weight loading fails with a shape mismatch.
    # This is safe because we load ALL weights (base + head) from the trained file anyway.
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(150, 150, 3),
        include_top=False,
        weights=None,
    )
    base_model.trainable = False

    MODEL = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    # Build the model so weight shapes are defined before loading
    MODEL.build((None, 150, 150, 3))

    # Load ALL trained weights (both EfficientNet base + custom head)
    MODEL.load_weights(MODEL_PATH)

    # Load the index-to-label mapping: {0: 'cats', 1: 'dogs'}
    IDX2LABEL = joblib.load(IDX2LABEL_PATH)

    print(f"Model loaded from: {MODEL_PATH}")
    print(f"Labels: {IDX2LABEL}")

    yield  # App is running and serving requests

    # Cleanup on shutdown (free memory)
    MODEL = None
    IDX2LABEL = None


# ──────────────────────────────────────────────
# FastAPI app initialization
# ──────────────────────────────────────────────
app = FastAPI(
    title="Dogs vs Cats Classifier",
    description="Upload an image to classify it as a **cat** or a **dog**.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow cross-origin requests so a frontend (React, etc.) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten this in production to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Helper: preprocess a single image for prediction
# ──────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Convert raw image bytes into a preprocessed NumPy array
    ready for the EfficientNetB0 model.

    Steps:
      1. Open image and convert to RGB (handles grayscale / RGBA uploads).
      2. Resize to 150x150 to match the training input shape.
      3. Convert to float32 NumPy array.
      4. Add batch dimension → shape becomes (1, 150, 150, 3).
      5. Apply EfficientNet-specific preprocessing (scaling to [-1, 1]).
    """
    # Open the uploaded image and ensure it's RGB
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Resize to match training target_size
    image = image.resize(IMAGE_SIZE)

    # Convert to numpy array with float32 precision
    image_array = np.array(image, dtype=np.float32)

    # Add batch dimension: (150, 150, 3) → (1, 150, 150, 3)
    image_array = np.expand_dims(image_array, axis=0)

    # Apply the same preprocessing used during training
    # EfficientNet preprocess_input scales pixels to [-1, 1]
    image_array = tf.keras.applications.efficientnet.preprocess_input(image_array)

    return image_array


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.get("/")
async def root():
    """Health-check / welcome endpoint."""
    return {
        "message": "Dogs vs Cats Classifier API",
        "usage": "POST an image to /predict",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept an image upload and return the predicted class (cat or dog)
    along with the confidence score.

    - **file**: An image file (JPEG, PNG, BMP, WEBP).

    Returns:
        - **prediction**: 'cats' or 'dogs'
        - **confidence**: float between 0 and 1
    """
    # Validate the uploaded file is an image
    allowed_types = ["image/jpeg", "image/png", "image/bmp", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Allowed: {allowed_types}",
        )

    # Read the raw bytes from the upload
    image_bytes = await file.read()

    # Preprocess the image to match training pipeline
    processed_image = preprocess_image(image_bytes)

    # Run inference — model outputs a sigmoid probability for class 1 (dogs)
    prediction_prob = MODEL.predict(processed_image, verbose=0)

    # Convert probability to class index: >0.5 → dogs (1), ≤0.5 → cats (0)
    class_idx = int(prediction_prob[0][0] > 0.5)

    # Map index to human-readable label
    label = IDX2LABEL[class_idx]

    # Confidence: how sure the model is about its prediction
    # If predicted dogs (1), confidence = probability; if cats (0), confidence = 1 - probability
    confidence = float(prediction_prob[0][0]) if class_idx == 1 else 1.0 - float(prediction_prob[0][0])

    return {
        "prediction": label,
        "confidence": round(confidence, 4),
    }
