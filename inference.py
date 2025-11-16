from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = Path("dogcat_model.pth")

image_size = 224
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

class DogCatClassifier:
    def __init__(self, model_path: Path):
        checkpoint = torch.load(model_path, map_location=DEVICE)
        classes = checkpoint["classes"]

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(classes))

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()

        self.model = model
        self.classes = classes

    def predict(self, img: Image.Image) -> Tuple[str, float]:
        x = transform(img).unsqueeze(0).to(DEVICE)  # [1, C, H, W]
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
            conf, pred_idx = torch.max(probs, 1)
        return self.classes[pred_idx.item()], conf.item()

# simple CLI test
if __name__ == "__main__":
    clf = DogCatClassifier(MODEL_PATH)
    img = Image.open("some_test_image.jpg").convert("RGB")
    label, conf = clf.predict(img)
    print(f"Predicted: {label} ({conf:.2f})")

