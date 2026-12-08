import argparse
import random
import sys
from pathlib import Path
from PIL import Image

# Standalone settings (no imports from src required)
IMAGE_SIZE = (224, 224)
DEFAULT_SEED = 42
NUM_FRAMES = 10
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

VIDEO_EXTS = [".mp4", ".avi", ".mov"]
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]


# Splits a list into train 70%, val 15%, test 15% using a fixed seed
def split_list(items, seed=DEFAULT_SEED):
    shuffled = list(items)
    random.seed(seed)
    random.shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * TRAIN_RATIO)
    n_val = int(total * VAL_RATIO)

    train_part = shuffled[:n_train]
    val_part = shuffled[n_train : n_train + n_val]
    test_part = shuffled[n_train + n_val :]
    return train_part, val_part, test_part


# Counts all image files inside a folder
def count_images_in_folder(folder_path):
    if not folder_path.exists():
        return 0
    return sum(1 for f in folder_path.iterdir() if f.suffix.lower() in IMAGE_EXTS)


# Prints total count of images in each split and class
def print_dataset_summary(output_dir):
    print("\n=== Dataset Summary ===")
    for split_name in ["train", "val", "test"]:
        real_count = count_images_in_folder(output_dir / split_name / "real")
        fake_count = count_images_in_folder(output_dir / split_name / "fake")
        total = real_count + fake_count
        print(f"[{split_name.upper()}] Real: {real_count} | Fake: {fake_count} | Total: {total}")
    print("========================")


# Extracts 10 frames from a video, crops faces, and saves them
def process_single_video(video_path, save_folder, extract_fn, crop_fn):
    frames = extract_fn(video_path, num_frames=NUM_FRAMES)
    saved_count = 0
    skipped_count = 0

    for idx, frame in enumerate(frames):
        face = crop_fn(frame)
        if face is not None:
            # Name file like <videoname>_frame03.jpg
            out_filename = f"{video_path.stem}_frame{idx + 1:02d}.jpg"
            face.save(save_folder / out_filename)
            saved_count += 1
        else:
            skipped_count += 1

    return saved_count, skipped_count


# Processes one class of videos with a 70/15/15 split by video
def process_videos_class(class_dir, out_dir, label, extract_fn, crop_fn, seed=DEFAULT_SEED):
    if not class_dir.exists():
        print(f"Warning: Directory '{class_dir}' does not exist.")
        return 0

    videos = sorted([f for f in class_dir.iterdir() if f.suffix.lower() in VIDEO_EXTS])
    train_vids, val_vids, test_vids = split_list(videos, seed=seed)
    splits = [("train", train_vids), ("val", val_vids), ("test", test_vids)]

    total_skipped = 0
    for split_name, video_list in splits:
        target_folder = out_dir / split_name / label
        target_folder.mkdir(parents=True, exist_ok=True)
        for vid_path in video_list:
            _, skipped = process_single_video(vid_path, target_folder, extract_fn, crop_fn)
            total_skipped += skipped

    print(f"[{label.upper()} Videos] Processed {len(videos)} videos. Skipped {total_skipped} frames without faces.")
    return total_skipped


# Main handler for building dataset from videos (imports video tools on demand)
def build_from_videos(input_dir, output_dir, seed=DEFAULT_SEED):
    # Only import video/face modules when running video mode
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))

    try:
        from src.preprocess import crop_face, extract_frames
    except ImportError as error:
        print(f"Error importing video preprocessing tools: {error}")
        return

    print(f"\nBuilding dataset from videos in: {input_dir}")
    process_videos_class(input_dir / "real", output_dir, "real", extract_frames, crop_face, seed=seed)
    process_videos_class(input_dir / "fake", output_dir, "fake", extract_frames, crop_face, seed=seed)
    print_dataset_summary(output_dir)


# Processes one class of face images with sampling, resizing, and 70/15/15 split
def process_images_class(class_dir, out_dir, label, max_per_class=3000, seed=DEFAULT_SEED):
    if not class_dir.exists():
        print(f"Warning: Directory '{class_dir}' does not exist.")
        return

    images = sorted([f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS])
    random.seed(seed)
    random.shuffle(images)

    # Limit to max_per_class
    if len(images) > max_per_class:
        images = images[:max_per_class]

    train_imgs, val_imgs, test_imgs = split_list(images, seed=seed)
    splits = [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]

    for split_name, img_list in splits:
        target_folder = out_dir / split_name / label
        target_folder.mkdir(parents=True, exist_ok=True)
        for img_path in img_list:
            try:
                img = Image.open(img_path).convert("RGB")
                # Images are already face photos, resize directly to 224x224
                resized = img.resize(IMAGE_SIZE)
                resized.save(target_folder / img_path.name)
            except Exception as err:
                print(f"Skipping corrupt image {img_path.name}: {err}")

    print(f"[{label.upper()} Images] Selected and saved {len(images)} images.")


# Main handler for building dataset from face images (standalone mode)
def build_from_images(input_dir, output_dir, max_per_class=3000, seed=DEFAULT_SEED):
    print(f"\nBuilding dataset from images in: {input_dir}")
    process_images_class(input_dir / "real", output_dir, "real", max_per_class, seed=seed)
    process_images_class(input_dir / "fake", output_dir, "fake", max_per_class, seed=seed)
    print_dataset_summary(output_dir)


# Entry point parsing command-line arguments
def main():
    parser = argparse.ArgumentParser(description="Build training datasets from videos or face images.")
    parser.add_argument("mode", choices=["videos", "images"], help="Processing mode: 'videos' or 'images'")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to folder with real/ and fake/ subfolders")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to destination dataset folder")
    parser.add_argument("--max_per_class", type=int, default=3000, help="Max images per class in image mode (default 3000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for splitting (default 42)")

    args = parser.parse_args()
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)

    if not input_path.exists():
        print(f"Error: Input directory '{input_path}' does not exist.")
        return

    if args.mode == "videos":
        build_from_videos(input_path, output_path, seed=args.seed)
    else:
        build_from_images(input_path, output_path, max_per_class=args.max_per_class, seed=args.seed)


if __name__ == "__main__":
    main()
