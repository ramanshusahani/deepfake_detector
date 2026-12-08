import sys
from pathlib import Path
from PIL import Image

# Add project root directory to Python search path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.preprocess import extract_frames, crop_face

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


# Deletes any old files in the output directory before a new run
def clear_output_folder(folder_path):
    folder_path.mkdir(exist_ok=True)
    for file_path in folder_path.iterdir():
        if file_path.is_file():
            file_path.unlink()


# Processes a single image file, crops face, and saves it
def process_image(image_path, output_dir):
    print(f"\nProcessing image: {image_path}")
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as error:
        print(f"Error opening image: {error}")
        return

    face = crop_face(image)
    if face is not None:
        output_file = output_dir / "face_01.jpg"
        face.save(output_file)
        print(f"Face found -> Saved to {output_file.name}")
        print(f"Done! Successfully saved face crop in: {output_dir}/")
    else:
        print("No face found.")


# Processes a video file, crops faces from frames, and saves them
def process_video(video_path, output_dir):
    print(f"\nProcessing video: {video_path}")
    print("Extracting frames...")
    frames = extract_frames(video_path)
    print(f"Extracted {len(frames)} frames from video.")

    saved_count = 0
    for i, frame in enumerate(frames):
        face = crop_face(frame)
        if face is not None:
            output_file = output_dir / f"face_{i+1:02d}.jpg"
            face.save(output_file)
            saved_count += 1
            print(f"  Frame {i+1:02d}: Face found -> Saved to {output_file.name}")
        else:
            print(f"  Frame {i+1:02d}: No face detected.")

    print(f"\nDone! Successfully saved {saved_count} face crops in: {output_dir}/")


# Main test function that detects images vs videos and runs preprocessing
def test_preprocess():
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Enter path to an image or video: ").strip()

    path_obj = Path(file_path)
    if not path_obj.is_file():
        print(f"Error: File not found at '{file_path}'.")
        return

    output_dir = project_root / "test_output"
    clear_output_folder(output_dir)

    # Check extension to decide image vs video
    if path_obj.suffix.lower() in IMAGE_EXTENSIONS:
        process_image(path_obj, output_dir)
    else:
        process_video(path_obj, output_dir)


if __name__ == "__main__":
    test_preprocess()
