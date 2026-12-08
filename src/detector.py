from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
from transformers import pipeline
import src.config as config

# Cache loaded models so we do not reload weights on every call
model_pipeline = None
finetuned_model = None
finetuned_device = None

# Preprocessing transform matching fine-tuned training
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(config.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# Loads the fine-tuned EfficientNet-B0 checkpoint once and moves it to device
def get_finetuned_model():
    global finetuned_model, finetuned_device
    if finetuned_model is not None:
        return finetuned_model, finetuned_device

    # Resolve relative paths against project root so it works from any folder
    ckpt_path = Path(config.MODEL_PATH)
    if not ckpt_path.is_absolute():
        ckpt_path = config.BASE_DIR / ckpt_path

    if not ckpt_path.is_file():
        print(f"Error: Fine-tuned checkpoint not found at '{ckpt_path}'.")
        return None, None

    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(1280, 2)  # 0 = real, 1 = fake

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    finetuned_device = config.get_device()
    finetuned_model = model.to(finetuned_device)
    finetuned_model.eval()
    return finetuned_model, finetuned_device


# Runs prediction using the fine-tuned EfficientNet-B0 model
def predict_with_finetuned(pil_image):
    model, device = get_finetuned_model()
    if model is None:
        return {"label": "Real", "confidence": 0.0}

    rgb_image = pil_image.convert("RGB")
    tensor = EVAL_TRANSFORM(rgb_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        real_prob = float(probs[0][0].item())
        fake_prob = float(probs[0][1].item())

    if fake_prob >= 0.5:
        return {"label": "Fake", "confidence": round(fake_prob, 4)}
    return {"label": "Real", "confidence": round(real_prob, 4)}


# Runs prediction using the Hugging Face baseline pipeline
def predict_with_baseline(pil_image):
    global model_pipeline

    # Load the Hugging Face model the first time this branch runs
    if model_pipeline is None:
        device = config.get_device()
        model_pipeline = pipeline(
            "image-classification",
            model=config.MODEL_NAME,
            device=device
        )

    predictions = model_pipeline(pil_image)
    top_pred = predictions[0]
    predicted_label = top_pred["label"]
    confidence_score = float(top_pred["score"])

    if "fake" in predicted_label.lower():
        final_label = "Fake"
    else:
        final_label = "Real"

    return {"label": final_label, "confidence": round(confidence_score, 4)}


# Predicts whether a single PIL image is 'Real' or 'Fake'
def predict_image(pil_image):
    if pil_image is None or not isinstance(pil_image, Image.Image):
        print("Error: A valid PIL image must be provided.")
        return {"label": "Real", "confidence": 0.0}

    if config.USE_FINETUNED:
        return predict_with_finetuned(pil_image)
    return predict_with_baseline(pil_image)
