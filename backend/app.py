import os
import numpy as np
from PIL import Image
import tensorflow as tf
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import io

app = FastAPI(
    title="Skin Disease Classification API",
    description="An API to classify skin lesions using a trained Deep Learning model.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'skin_cancer_model.h5')
ENCODER_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'label_encoder.joblib')

model = None
label_encoder = None

@app.on_event("startup")
def load_model_and_encoder():
    """Load the model and encoder when the application starts."""
    global model, label_encoder
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            print("[INFO] Model loaded successfully.")
        else:
            print(f"[ERROR] Model file not found at: {MODEL_PATH}")
        
        if os.path.exists(ENCODER_PATH):
            label_encoder = joblib.load(ENCODER_PATH)
            print("[INFO] LabelEncoder loaded successfully.")
        else:
            print(f"[ERROR] LabelEncoder file not found at: {ENCODER_PATH}")

    except Exception as e:
        print(f"[ERROR] Error loading model or encoder: {e}")

IMG_SIZE = (64, 64)

CLASS_NAMES = {
    'akiec': 'Actinic Keratoses',
    'bcc': 'Basal Cell Carcinoma',
    'bkl': 'Benign Keratosis-like Lesions',
    'df': 'Dermatofibroma',
    'mel': 'Melanoma',
    'nv': 'Melanocytic Nevi',
    'vasc': 'Vascular Lesions'
}

@app.get("/", tags=["Health Check"])
def read_root():
    """A simple health check endpoint to confirm the API is running."""
    return {"status": "ok", "message": "Skin Disease Classification API is running!"}

@app.post("/predict", tags=["Prediction"])
async def predict(file: UploadFile = File(...)):
    """
    Receives an image, processes it, and returns the predicted skin lesion class.
    
    - **file**: The image file to be classified.
    """
    if model is None or label_encoder is None:
        raise HTTPException(status_code=500, detail="Model or encoder is not loaded.")

    contents = await file.read()
    
    try:
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        img = img.resize(IMG_SIZE)
        img_array = np.asarray(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array)
        predicted_class_index = np.argmax(prediction, axis=1)[0]
        
        predicted_class_name_short = label_encoder.inverse_transform([predicted_class_index])[0]
        predicted_class_name_full = CLASS_NAMES.get(predicted_class_name_short, "Unknown")
        
        confidence = float(prediction[0][predicted_class_index])

        return {
            "filename": file.filename,
            "prediction": predicted_class_name_full,
            "prediction_code": predicted_class_name_short,
            "confidence": f'{confidence:.2%}'
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during prediction: {str(e)}")