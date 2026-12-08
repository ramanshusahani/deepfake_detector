from pathlib import Path

# Paths to important project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model settings
USE_FINETUNED = True
MODEL_PATH = "models/best.pth"
# Pretrained Hugging Face model for deepfake detection (baseline)
MODEL_NAME = "hamzenium/ViT-Deepfake-Classifier"
IMAGE_SIZE = (224, 224)

# Video settings
NUM_FRAMES = 10  # number of frames to extract from each video

# Face detection settings
FACE_MIN_CONFIDENCE = 0.95  # minimum detection probability for MTCNN
FACE_MIN_SIZE = 60          # minimum face width and height in pixels (60x60)

# Classification thresholds
LIKELY_REAL_MAX = 0.5  # scores at or below this are Likely Real
LIKELY_FAKE_MIN = 0.5  # scores at or above this are Likely Fake


# This function checks what hardware is available (CUDA, Apple Silicon MPS, or CPU)
def get_device():
    try:
        import torch
    except ImportError:
        print("Note: PyTorch is not installed yet. Using 'cpu' for now.")
        return "cpu"

    # 1. Check for Nvidia GPU
    if torch.cuda.is_available():
        return "cuda"

    # 2. Check for Apple Silicon GPU (M1/M2 Mac)
    if torch.backends.mps.is_available():
        return "mps"

    # 3. Default to regular CPU
    return "cpu"


# This function prints out all settings so we can check them
def show_config():
    device = get_device()
    print("=== Deepfake Detection Configuration ===")
    print("Project Directory:", BASE_DIR)
    print("Device Selected:  ", device)
    print("Model Name:       ", MODEL_NAME)
    print("Image Size:       ", IMAGE_SIZE)
    print("Video Frames:     ", NUM_FRAMES)
    print("========================================")


if __name__ == "__main__":
    show_config()
