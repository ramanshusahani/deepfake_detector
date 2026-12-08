from pathlib import Path
import cv2
from PIL import Image
from facenet_pytorch import MTCNN
import src.config as config

# Cache the face detector so we do not reload it on every frame
face_detector = None


# Returns the MTCNN face detector, creating it once on CPU for stability
def get_face_detector():
    global face_detector
    if face_detector is None:
        face_detector = MTCNN(keep_all=True, device="cpu")
    return face_detector


# Finds the largest face, crops it with a margin, and resizes to 224x224
def crop_face(pil_image):
    if pil_image is None or not isinstance(pil_image, Image.Image):
        print("Warning: A valid PIL Image must be provided to crop_face.")
        return None

    detector = get_face_detector()
    try:
        boxes, probs = detector.detect(pil_image)
    except Exception as error:
        print(f"Warning: Face detection failed with error: {error}")
        return None

    # Return None if no boxes or probabilities were found
    if boxes is None or probs is None:
        return None

    # Filter boxes by confidence and minimum face size
    valid_boxes = []
    for box, prob in zip(boxes, probs):
        if prob is not None and prob >= config.FACE_MIN_CONFIDENCE:
            width = box[2] - box[0]
            height = box[3] - box[1]
            if width >= config.FACE_MIN_SIZE and height >= config.FACE_MIN_SIZE:
                valid_boxes.append(box)

    # Return None if no detection passed the quality thresholds
    if not valid_boxes:
        return None

    # Find the largest face among the valid boxes
    largest_box = valid_boxes[0]
    max_area = 0
    for box in valid_boxes:
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            largest_box = box

    x1, y1, x2, y2 = largest_box

    # Add a 15% margin around the detected face
    width = x2 - x1
    height = y2 - y1
    margin_x = width * 0.15
    margin_y = height * 0.15

    # Ensure box coordinates do not go outside image boundaries
    crop_x1 = max(0, int(x1 - margin_x))
    crop_y1 = max(0, int(y1 - margin_y))
    crop_x2 = min(pil_image.width, int(x2 + margin_x))
    crop_y2 = min(pil_image.height, int(y2 + margin_y))

    # Crop and resize the face
    cropped = pil_image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    return cropped.resize(config.IMAGE_SIZE)


# Picks evenly spaced frames from a video and returns them as PIL images
def extract_frames(video_path, num_frames=None):
    if num_frames is None:
        num_frames = config.NUM_FRAMES

    # Open the video file
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video at '{video_path}'.")
        return []

    # Get total frames in the video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print(f"Error: Video at '{video_path}' contains no frames.")
        cap.release()
        return []

    # Calculate step size to pick frames evenly across the video
    step = max(1, total_frames // num_frames)
    frame_indices = [i * step for i in range(num_frames) if i * step < total_frames]

    frames = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()
        if success:
            # Convert color from OpenCV BGR to standard RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb_frame))

    cap.release()
    return frames
