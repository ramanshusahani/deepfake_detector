import sys
import tempfile
from pathlib import Path
import streamlit as st

# Add project root directory to Python search path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.analyze import analyze
import src.config as config

MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB limit


# Saves the uploaded file to a temporary file on disk and returns its path
def save_temp_file(uploaded_file):
    file_suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


# Displays the detection verdict, face crops, and disclaimer note
def display_results(result, is_video):
    # If no face was found or an error occurred, show a friendly warning and no verdict
    if result["label"] in ["No Face Found", "Unsupported", "Error"]:
        st.warning(result["message"])
        return

    # Calculate overall fake score from frame scores
    if result["frame_scores"]:
        fake_score = sum(result["frame_scores"]) / len(result["frame_scores"])
    elif result["label"] == "Fake":
        fake_score = result["confidence"]
    else:
        fake_score = 1.0 - result["confidence"]

    # Show the verdict based on configured thresholds
    st.subheader("Analysis Result")
    if fake_score >= config.LIKELY_FAKE_MIN:
        st.error("Likely Fake (Manipulated)")
    elif fake_score <= config.LIKELY_REAL_MAX:
        st.success("Likely Real")
    else:
        st.warning("Uncertain")

    # For videos, report how many frames were flagged as manipulated
    if is_video:
        flagged = result["frames_flagged"]
        total_used = result["faces_used"]
        st.write(f"**{flagged} of {total_used} frames flagged as manipulated**")

    # Small caption under the verdict
    st.caption(
        "Estimate from a baseline model. It can miss newer AI-generated images, "
        "illustrations and face swaps, so treat it as a first check, not proof."
    )

    # Show how many frames had a face
    st.write(f"Faces detected in {result['frames_with_face']} frame(s).")

    # Show up to 5 sample face crops that were analyzed
    sample_faces = result.get("sample_faces", [])[:5]
    if sample_faces:
        st.write("Sample Analyzed Faces:")
        cols = st.columns(len(sample_faces))
        for index, col in enumerate(cols):
            col.image(sample_faces[index], caption=f"Face {index + 1}", width=200)

    # Educational and realistic disclaimer note
    st.info(
        "Note: This is a probability estimate, not proof. The current model "
        "is a baseline and may miss newer or different types of fakes."
    )


# Main Streamlit web application
def main():
    st.title("Deepfake Detector")
    st.write(
        "Upload an image or short video to analyze whether human faces in the media "
        "show signs of digital manipulation."
    )

    # File uploader supporting images and videos up to 50 MB
    uploaded_file = st.file_uploader(
        "Choose an image or video file (max 50 MB)",
        type=["jpg", "jpeg", "png", "mp4", "mov", "avi"],
    )

    if uploaded_file is None:
        return

    # Check file size limit
    if uploaded_file.size > MAX_FILE_SIZE_BYTES:
        st.error("Error: File size exceeds the 50 MB limit. Please upload a smaller file.")
        return

    # Determine if the file is a video
    file_ext = Path(uploaded_file.name).suffix.lower()
    is_video = file_ext in [".mp4", ".mov", ".avi"]

    # Save to temp file and analyze, ensuring temp file is always deleted
    temp_path = save_temp_file(uploaded_file)
    try:
        with st.spinner("Analyzing media, please wait..."):
            result = analyze(temp_path)
    finally:
        # Always remove the temporary file after analysis
        if temp_path.exists():
            temp_path.unlink()

    display_results(result, is_video)


if __name__ == "__main__":
    main()
