import sys
from pathlib import Path
from PIL import Image

# Add project root directory to Python search path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import src.config as config
import src.detector as detector


# Returns 'Real' or 'Fake' based on the file name
def get_true_label(filename):
    name_lower = filename.lower()
    if name_lower.startswith("real"):
        return "Real"
    if name_lower.startswith("fake"):
        return "Fake"
    return "Unknown"


# Finds all valid real and fake images in a folder
def get_image_files(folder_path):
    # Check if folder exists
    if not folder_path.exists():
        print(f"Error: Folder '{folder_path}' does not exist.")
        return []

    valid_images = []
    for file_path in sorted(folder_path.iterdir()):
        # Check if the file is a picture
        is_image = file_path.suffix.lower() in [".jpg", ".jpeg", ".png"]
        # Skip files whose names do not start with real or fake
        has_valid_name = get_true_label(file_path.name) != "Unknown"
        if is_image and has_valid_name:
            valid_images.append(file_path)

    return valid_images


# Prints the accuracy summary statistics
def print_summary(total, correct, real_real, real_fake, fake_fake, fake_real):
    print("\n=== Evaluation Summary ===")
    print(f"Total Correct: {correct} out of {total}")
    print(f"Real Images:   {real_real} predicted Real, {real_fake} predicted Fake")
    print(f"Fake Images:   {fake_fake} predicted Fake, {fake_real} predicted Real")
    print("==========================")


# Evaluates the detector model on images in the specified folder
def run_folder_test():
    # 1. First optional argument: Model name
    if len(sys.argv) > 1:
        config.MODEL_NAME = sys.argv[1]
        # Reset cached model pipeline to load the newly chosen model
        detector.model_pipeline = None

    # 2. Second optional argument: Folder path
    if len(sys.argv) > 2:
        folder_path = Path(sys.argv[2])
    else:
        folder_path = config.DATA_DIR / "samples"

    image_files = get_image_files(folder_path)
    if not image_files:
        print(f"Error: No valid real/fake images found in '{folder_path}'.")
        return

    print(f"Using model:  {config.MODEL_NAME}")
    print(f"Using folder: {folder_path}")

    # Track evaluation metrics
    correct = 0
    real_as_real = 0
    real_as_fake = 0
    fake_as_fake = 0
    fake_as_real = 0

    print(f"\n{'Filename':<15} | {'True Label':<10} | {'Predicted':<10} | {'Confidence':<10}")
    print("-" * 55)

    for index, file_path in enumerate(image_files):
        # Open image safely
        try:
            image = Image.open(file_path).convert("RGB")
        except Exception as error:
            print(f"Skipping {file_path.name}: {error}")
            continue

        result = detector.predict_image(image)

        # Print raw id2label mapping after loading the model on the first image
        if index == 0 and detector.model_pipeline is not None:
            raw_labels = detector.model_pipeline.model.config.id2label
            print(f"(Raw model config id2label: {raw_labels})\n")

        true_label = get_true_label(file_path.name)
        pred_label = result["label"]
        confidence = result["confidence"]

        # Check if prediction matches true label
        if pred_label == true_label:
            correct += 1

        # Track Real vs Fake counts
        if true_label == "Real":
            if pred_label == "Real":
                real_as_real += 1
            else:
                real_as_fake += 1
        elif true_label == "Fake":
            if pred_label == "Fake":
                fake_as_fake += 1
            else:
                fake_as_real += 1

        print(f"{file_path.name:<15} | {true_label:<10} | {pred_label:<10} | {confidence:>8.2%}")

    print("-" * 55)
    print_summary(len(image_files), correct, real_as_real, real_as_fake, fake_as_fake, fake_as_real)


if __name__ == "__main__":
    run_folder_test()
