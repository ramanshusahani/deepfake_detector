import sys
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0

# Add project root directory to Python search path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import src.config as config
from src.preprocess import crop_face

IMAGE_EXTS = [".jpg", ".jpeg", ".png"]


# Builds EfficientNet-B0 with 2 output classes and loads models/best.pth
def load_checkpoint_model(checkpoint_path, device):
    model = efficientnet_b0(weights=None)
    # Replace final layer to match 2 classes: 0 = real, 1 = fake
    model.classifier[1] = nn.Linear(1280, 2)

    # Load weights on CPU first, then move to the target device
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


# Returns the same preprocessing transform used during training
def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# Predicts whether a cropped face image is Real (0) or Fake (1)
def predict_face(model, face_image, transform, device):
    tensor = transform(face_image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        # Index 1 corresponds to fake probability (0 = real, 1 = fake)
        fake_prob = float(probs[0][1].item())

    pred_label = "Fake" if fake_prob >= 0.5 else "Real"
    return pred_label, fake_prob


# Returns 'Real' or 'Fake' from the filename, or None if it does not match
def get_true_label(filename):
    name_lower = filename.lower()
    if name_lower.startswith("real"):
        return "Real"
    if name_lower.startswith("fake"):
        return "Fake"
    return None


# Finds all valid real and fake image files in the given folder
def collect_images(folder_path):
    files = []
    for file_path in sorted(folder_path.iterdir()):
        is_image = file_path.suffix.lower() in IMAGE_EXTS
        has_label = get_true_label(file_path.name) is not None
        if is_image and has_label:
            files.append(file_path)
    return files


# Runs face cropping and prediction on one image, returning (true_label, pred_label)
def check_single_image(file_path, model, transform, device):
    try:
        image = Image.open(file_path).convert("RGB")
    except Exception as error:
        print(f"{file_path.name:<18} | skipped ({error})")
        return None, None

    # Crop face and skip if no face is found
    face = crop_face(image)
    if face is None:
        print(f"{file_path.name:<18} | no face")
        return None, None

    true_label = get_true_label(file_path.name)
    pred_label, fake_prob = predict_face(model, face, transform, device)
    print(f"{file_path.name:<18} | {true_label:<6} | {pred_label:<6} | {fake_prob:>8.4f}")
    return true_label, pred_label


# Evaluates all images and prints the accuracy summary
def evaluate_images(image_files, model, transform, device):
    counts = {"total": 0, "correct": 0, "real": 0, "real_ok": 0, "fake": 0, "fake_ok": 0}
    print(f"\n{'Filename':<18} | {'True':<6} | {'Pred':<6} | {'Fake Prob':<10}")
    print("-" * 48)

    for file_path in image_files:
        true_label, pred_label = check_single_image(file_path, model, transform, device)
        if true_label is None:
            continue
        counts["total"] += 1
        if pred_label == true_label:
            counts["correct"] += 1
        key = "real" if true_label == "Real" else "fake"
        counts[key] += 1
        if pred_label == true_label:
            counts[f"{key}_ok"] += 1

    print("-" * 48)
    print(f"Total Correct: {counts['correct']} out of {counts['total']}")
    print(f"Real Correct:  {counts['real_ok']} out of {counts['real']}")
    print(f"Fake Correct:  {counts['fake_ok']} out of {counts['fake']}")


# Entry point: validates arguments, loads checkpoint, and runs folder evaluation
def test_folder():
    folder_arg = sys.argv[1] if len(sys.argv) > 1 else input("Enter path to image folder: ").strip()
    folder_path = Path(folder_arg)
    if not folder_path.is_dir():
        print(f"Error: Folder '{folder_path}' does not exist.")
        return

    checkpoint_path = project_root / "models" / "best.pth"
    if not checkpoint_path.is_file():
        print(f"Error: Checkpoint not found at '{checkpoint_path}'.")
        return

    image_files = collect_images(folder_path)
    if not image_files:
        print(f"Error: No images starting with 'real' or 'fake' found in '{folder_path}'.")
        return

    device = config.get_device()
    print(f"Using device: {device} | Model: {checkpoint_path.name}")
    model = load_checkpoint_model(checkpoint_path, device)
    evaluate_images(image_files, model, get_eval_transform(), device)


if __name__ == "__main__":
    test_folder()
