"""
Inference wrapper for the trained EfficientNet Pokémon classifier.
Used by the Gradio app and standalone evaluation.

Example:
    clf = PokemonClassifier("models/best.pth", "models/class_names.json")
    predictions = clf.predict(Image.open("pikachu.png"))
    # [("pikachu", 0.97), ("raichu", 0.02), ("pichu", 0.01)]
"""

from __future__ import annotations

import json

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PokemonClassifier:
    def __init__(
        self,
        weights_path: str,
        class_names_path: str,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        with open(class_names_path) as f:
            self.classes = json.load(f)

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, len(self.classes)
        )
        model.load_state_dict(
            torch.load(weights_path, map_location=self.device)
        )
        model.to(self.device).eval()
        self.model = model

    def predict(self, image: Image.Image, top_k: int = 3) -> list[tuple[str, float]]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        x = INFERENCE_TRANSFORMS(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        top = probs.topk(top_k)
        return [
            (self.classes[i], float(p))
            for i, p in zip(top.indices.tolist(), top.values.tolist())
        ]
