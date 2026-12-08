import sys
from pathlib import Path

# Add project root directory to Python search path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.analyze import analyze
from src.detector import predict_image


# Prints the fake probability for each cropped face frame in a video
def print_frame_probabilities(sample_faces):
    if not sample_faces:
        return

    print("\nPer-Frame Fake Probabilities:")
    scores = []
    for i, face in enumerate(sample_faces):
        pred = predict_image(face)
        # Calculate probability of being Fake
        if pred["label"] == "Fake":
            fake_prob = pred["confidence"]
        else:
            fake_prob = 1.0 - pred["confidence"]

        scores.append(round(fake_prob, 4))
        print(f"  Frame {i+1:02d}: {fake_prob:.4f} ({fake_prob:.2%})")

    print(f"\nFrame scores list: {scores}")


# Tests the analyze function on an image or video and prints the report
def test_analyze_file():
    # Check if user passed a file path as an argument
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Enter path to an image or video: ").strip()

    print(f"\nAnalyzing: {file_path} ...")
    result = analyze(file_path)

    # Print analysis report
    print("\n=== Analysis Report ===")
    print(f"File:                 {file_path}")
    print(f"Prediction:           {result['label']}")
    print(f"Confidence:           {result['confidence']:.2%}")
    print(f"Faces Used:           {result['faces_used']}")
    print(f"Frames With Face:     {result['frames_with_face']}")
    print(f"Frames Without Face:  {result['frames_without_face']}")
    print(f"Status Message:       {result['message']}")
    print("========================")

    # For videos, also print the fake probability of each frame
    is_video = Path(file_path).suffix.lower() in [".mp4", ".avi", ".mov"]
    if is_video and result["sample_faces"]:
        print_frame_probabilities(result["sample_faces"])


if __name__ == "__main__":
    test_analyze_file()
