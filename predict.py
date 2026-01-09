import torch
from torchvision import transforms, datasets
from PIL import Image
import matplotlib.pyplot as plt
import os

# -----------------------
# CONFIG
# -----------------------
DATA_DIR = "dataset/val"   # validation folder
MODEL_PATH = "skin_model.pth"
IMG_SIZE = 224
NUM_CLASSES = 7

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------
# TRANSFORMS
# -----------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------
# LOAD DATASET
# -----------------------
val_ds = datasets.ImageFolder(DATA_DIR, transform=transform)
class_names = val_ds.classes

# -----------------------
# LOAD MODEL
# -----------------------
from backend.model import create_model   # must match your training

model = create_model(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# -----------------------
# PICK ONE IMAGE
# -----------------------
img_path, true_label = val_ds.samples[0]

img = Image.open(img_path).convert("RGB")

# -----------------------
# PREDICTION
# -----------------------
img_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    pred_label = model(img_tensor).argmax(1).item()

# -----------------------
# OUTPUT
# -----------------------
print("Image Path:", img_path)
print("True Label:", true_label, "=", class_names[true_label])
print("Predicted Label:", pred_label, "=", class_names[pred_label])

plt.imshow(img)
plt.title(f"True: {class_names[true_label]} | Pred: {class_names[pred_label]}")
plt.axis("off")
plt.show()
