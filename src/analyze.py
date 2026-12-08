from pathlib import Path
from PIL import Image
from src.preprocess import extract_frames, crop_face
from src.detector import predict_image

# Supported file extensions
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]
VIDEO_EXTS = [".mp4", ".avi", ".mov"]


# Analyzes a single image file for deepfakes
def analyze_image(file_path):
    try:
        image = Image.open(file_path).convert("RGB")
    except Exception as error:
        return {
            "label": "Error",
            "confidence": 0.0,
            "faces_used": 0,
            "sample_faces": [],
            "frames_with_face": 0,
            "frames_without_face": 1,
            "frame_scores": [],
            "frames_flagged": 0,
            "message": f"Could not open image file: {error}",
        }

    # Find and crop face
    face = crop_face(image)
    if face is None:
        return {
            "label": "No Face Found",
            "confidence": 0.0,
            "faces_used": 0,
            "sample_faces": [],
            "frames_with_face": 0,
            "frames_without_face": 1,
            "frame_scores": [],
            "frames_flagged": 0,
            "message": "No face was detected in this image.",
        }

    # Predict real or fake
    result = predict_image(face)
    if result["label"] == "Fake":
        fake_prob = result["confidence"]
    else:
        fake_prob = 1.0 - result["confidence"]

    fake_prob = round(fake_prob, 4)
    flagged_count = 1 if fake_prob >= 0.5 else 0

    return {
        "label": result["label"],
        "confidence": result["confidence"],
        "faces_used": 1,
        "sample_faces": [face],
        "frames_with_face": 1,
        "frames_without_face": 0,
        "frame_scores": [fake_prob],
        "frames_flagged": flagged_count,
        "message": "Image analyzed successfully.",
    }


# Analyzes a video file by examining faces across multiple frames
def analyze_video(file_path):
    frames = extract_frames(file_path)
    if not frames:
        return {
            "label": "Error",
            "confidence": 0.0,
            "faces_used": 0,
            "sample_faces": [],
            "frames_with_face": 0,
            "frames_without_face": 0,
            "frame_scores": [],
            "frames_flagged": 0,
            "message": f"Could not read any frames from video: '{file_path}'.",
        }

    sample_faces = []
    fake_probabilities = []

    for frame in frames:
        face = crop_face(frame)
        if face is not None:
            sample_faces.append(face)
            pred = predict_image(face)
            # Calculate probability of being Fake
            if pred["label"] == "Fake":
                fake_prob = pred["confidence"]
            else:
                fake_prob = 1.0 - pred["confidence"]
            fake_probabilities.append(round(fake_prob, 4))

    # Check if any faces were detected
    if not sample_faces:
        return {
            "label": "No Face Found",
            "confidence": 0.0,
            "faces_used": 0,
            "sample_faces": [],
            "frames_with_face": 0,
            "frames_without_face": len(frames),
            "frame_scores": [],
            "frames_flagged": 0,
            "message": "No faces detected in any sampled video frames.",
        }

    # Count how many frames scored 0.5 or higher
    frames_flagged = sum(1 for score in fake_probabilities if score >= 0.5)

    # Average the fake probabilities across all face frames
    avg_fake_prob = sum(fake_probabilities) / len(fake_probabilities)
    if avg_fake_prob >= 0.5:
        overall_label = "Fake"
        overall_confidence = avg_fake_prob
    else:
        overall_label = "Real"
        overall_confidence = 1.0 - avg_fake_prob

    return {
        "label": overall_label,
        "confidence": round(overall_confidence, 4),
        "faces_used": len(sample_faces),
        "sample_faces": sample_faces,
        "frames_with_face": len(sample_faces),
        "frames_without_face": len(frames) - len(sample_faces),
        "frame_scores": fake_probabilities,
        "frames_flagged": frames_flagged,
        "message": "Video analyzed successfully.",
    }


# Main analysis function for images and short videos
def analyze(file_path):
    path_obj = Path(file_path)

    # Check if the file exists on disk
    if not path_obj.is_file():
        return {
            "label": "Error",
            "confidence": 0.0,
            "faces_used": 0,
            "sample_faces": [],
            "frames_with_face": 0,
            "frames_without_face": 0,
            "frame_scores": [],
            "frames_flagged": 0,
            "message": f"File not found: '{file_path}'. Please check the path.",
        }

    # Decide type from file extension
    ext = path_obj.suffix.lower()
    if ext in IMAGE_EXTS:
        return analyze_image(path_obj)
    elif ext in VIDEO_EXTS:
        return analyze_video(path_obj)
    else:
        return {
            "label": "Unsupported",
            "confidence": 0.0,
            "faces_used": 0,
            "sample_faces": [],
            "frames_with_face": 0,
            "frames_without_face": 0,
            "frame_scores": [],
            "frames_flagged": 0,
            "message": f"Unsupported file type '{ext}'. Supported: {IMAGE_EXTS + VIDEO_EXTS}",
        }
