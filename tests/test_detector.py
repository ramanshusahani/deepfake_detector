import sys
from pathlib import Path

# Add project root directory to Python's search path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from PIL import Image
from src.detector import predict_image


# Tests the deepfake detector on an image path given in the terminal
def test_single_image():
    # Check if user provided an image path in the command line
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Ask user for input if not provided via command line argument
        image_path = input("Enter path to an image file: ").strip()

    # Check if file exists
    file_path = Path(image_path)
    if not file_path.is_file():
        print(f"Error: Could not find image at '{image_path}'. Please check the path.")
        return

    # Try opening the image with Pillow
    try:
        image = Image.open(file_path).convert("RGB")
    except Exception as error:
        print(f"Error: Could not open image ({error}).")
        return

    # Run detection
    print(f"\nAnalyzing image: {image_path} ...")
    result = predict_image(image)

    # Print the result
    print("=== Detection Result ===")
    print(f"Label:      {result['label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("========================")


if __name__ == "__main__":
    test_single_image()
