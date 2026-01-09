from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import transforms
from PIL import Image
import io

from model import create_model



app = FastAPI()

# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = [
    "Actinic_keratoses",
    "Basal_cell_carcinoma",
    "Benign_keratosis",
    "Dermatofibroma",
    "Melanocytic_nevi",
    "Melanoma",
    "Vascular_lesions"
]

import os

# ... (existing imports)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Get absolute path to model
model_path = os.path.join(os.path.dirname(__file__), "skin_model.pth")

model = create_model(len(CLASS_NAMES))
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        pred = probs.argmax(1).item()
        confidence = probs[0][pred].item()

    return {
        "disease": CLASS_NAMES[pred],
        "confidence": round(confidence, 3)
    }















































