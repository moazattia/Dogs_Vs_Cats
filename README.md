# Dogs vs Cats Classifier API

A FastAPI application that classifies images as **cats** or **dogs** using a pre-trained EfficientNetB0 model (transfer learning).

## Model Details

| Property       | Value                          |
|----------------|--------------------------------|
| Base Model     | EfficientNetB0 (ImageNet)      |
| Input Size     | 150 x 150 x 3 (RGB)           |
| Output         | Binary — cat or dog            |
| Test Accuracy  | **98.3%**                      |
| Dataset        | [Kaggle Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data) |

The model was trained using transfer learning: EfficientNetB0 was used as a frozen feature extractor, with a custom classification head (GlobalAveragePooling → Dense 128 → Dropout 0.5 → Sigmoid).

## Project Structure

```
Dogs_Vs_Cats/
├── main.py                          # FastAPI application
├── requirements.txt                 # Python dependencies
├── .gitignore
├── README.md
└── src/
    ├── assets/
    │   ├── model.keras              # Trained model weights
    │   └── idx2label.joblib         # Label mapping {0: cats, 1: dogs}
    └── notebook/
        └── 03_CNN_dogs_vs__cats.ipynb  # Training notebook (Google Colab)
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Dogs_Vs_Cats.git
cd Dogs_Vs_Cats
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.

## API Endpoints

### `GET /`

Health check endpoint.

```json
{
  "message": "Dogs vs Cats Classifier API",
  "usage": "POST an image to /predict"
}
```

### `POST /predict`

Upload an image to get a prediction.

**Request:** `multipart/form-data` with a `file` field (JPEG, PNG, BMP, or WEBP).

**Response:**

```json
{
  "prediction": "dogs",
  "confidence": 0.9873
}
```

### Example usage with `curl`

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@my_photo.jpg"
```

### Example usage with Python

```python
import requests

with open("my_photo.jpg", "rb") as f:
    response = requests.post("http://localhost:8000/predict", files={"file": f})

print(response.json())
```

## Interactive Docs

Once the server is running, open **http://localhost:8000/docs** in your browser for the Swagger UI, where you can upload images and test the API directly.

## Tech Stack

- **FastAPI** — modern async web framework
- **TensorFlow / Keras** — model loading and inference
- **EfficientNetB0** — pre-trained CNN backbone
- **Pillow** — image processing
- **Uvicorn** — ASGI server
