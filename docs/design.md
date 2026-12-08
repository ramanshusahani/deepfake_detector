# Deepfake Detection System - Design Document

## 1. System Overview
The Deepfake Detection System is a web application that analyzes images and short videos to detect facial manipulation.
Users upload media through a Streamlit interface, which temporarily stores the file and passes it to the analysis pipeline.
The system extracts evenly spaced frames from videos, locates human faces using MTCNN, and crops them with a safety margin.
A deep learning vision model scores each cropped face to estimate whether it is authentic or digitally manipulated.
Finally, the application displays an overall verdict, frame statistics, sample face crops, and disclaimers before removing temporary files.

## 2. System Architecture
```mermaid
flowchart TD
    User["User Browser"] --> App["Streamlit UI (app/app.py)"]
    App --> Analyze["Analysis Pipeline (src/analyze.py)"]
    Analyze --> Config["Settings (src/config.py)"]
    Analyze --> Preprocess["Face Extractor (src/preprocess.py)"]
    Analyze --> Detector["Model Detector (src/detector.py)"]
    Preprocess --> MTCNN["MTCNN Face Detector"]
    Detector --> ViT["Pretrained ViT Model"]
```

## 3. Data Flow
```mermaid
flowchart LR
    Upload["Uploaded File"] --> Temp["Temp Disk File"]
    Temp --> Frames["Extracted Frames"]
    Frames --> Crops["224x224 Face Crops"]
    Crops --> Scores["Per-Frame Fake Probabilities"]
    Scores --> Verdict["Final Verdict and Report"]
```

## 4. Module Table
| File | Responsibility | Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| `src/config.py` | Central settings, thresholds, and device selection | None | Paths, thresholds, model name, device |
| `src/preprocess.py` | Extracts video frames and crops valid faces | Video or image path | PIL frames, 224x224 face crops |
| `src/detector.py` | Runs deepfake classification model | Single cropped face image | Real or Fake label with confidence score |
| `src/analyze.py` | Orchestrates end-to-end analysis | File path (image or video) | Result dict with verdict, scores, and crops |
| `app/app.py` | Web UI for uploading media and viewing results | User file upload | Streamlit interface and verdicts |

## 5. User Interface Wireframes
```
[ Upload Screen ]               [ Processing Screen ]
+---------------------------+   +---------------------------+
| Deepfake Detector         |   | Deepfake Detector         |
| Upload image/video (<50MB)|   | [file_upload_widget]      |
| [ Browse files / Drag ]   |   | (o) Analyzing media...    |
+---------------------------+   +---------------------------+

[ Result Screen ]               [ Error Screen ]
+---------------------------+   +---------------------------+
| Deepfake Detector         |   | Deepfake Detector         |
| Verdict: Likely Real      |   | [!] Warning:              |
| (Estimate from baseline)  |   | No face detected in media.|
| 0 of 10 frames flagged    |   | Please upload a file with |
| [Face 1] [Face 2] [Face 3]|   | a clear visible face.     |
+---------------------------+   +---------------------------+
```

## 6. Technology and Model Choices
- **Streamlit**: Fast and simple Python web framework for prototyping without writing JavaScript.
- **OpenCV**: Standard, efficient computer vision library used for video frame decoding.
- **MTCNN (facenet-pytorch)**: Reliable neural face detector that finds faces even under varying angles and lighting.
- **ViT Baseline (`hamzenium/ViT-Deepfake-Classifier`)**: Ready-to-use Hugging Face baseline trained on OpenForensics for initial testing.
- **Planned EfficientNet-B0 Fine-Tune**: Lightweight, high-accuracy CNN architecture well-suited for fast inference on an 8 GB RAM Mac.

## 7. Known Limitations
- **Limited Training Data**: The baseline model detects StyleGAN-style fakes well but misses newer diffusion faces and certain face-swap videos.
- **Visual Only**: Analyzes video frames only; does not analyze audio streams, speech synchronization, or temporal frame-to-frame consistency.
- **Single-Face Focus**: Crops and evaluates only the largest face found in each frame, ignoring background faces.
- **File Constraints**: Only supports uploaded files under 50 MB; live webcams or streaming URLs are not supported.

## 8. Test Plan
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC curve, and Confusion Matrix.
- **Datasets & Splits**: Mix of StyleGAN faces, SDFVD video frames, and modern AI images, split into 70% train, 15% validation, and 15% test by video ID to prevent data leakage.
- **Cross-Dataset Testing**: Test on a separate held-out dataset of unseen generators (Midjourney, DALL-E) to measure generalization.
- **App Error Cases**: Verify graceful handling for missing files, files >50 MB, unsupported file extensions (.txt, .pdf), and images with no human faces.

## 9. Planned Next Steps
1. **Dataset Preparation**: Curate balanced datasets including real faces, StyleGAN, SDFVD videos, and ChatGPT/Midjourney outputs.
2. **Model Fine-Tuning**: Fine-tune an EfficientNet-B0 model using data augmentation and class-balanced loss functions.
3. **Grad-CAM Explainability**: Add heatmap visualization to highlight which face regions (eyes, mouth, borders) triggered the prediction.
4. **Rigorous Evaluation**: Run cross-dataset tests and generate confusion matrix and ROC curves for the project report.
5. **Deployment**: Package the application into a lightweight container or demo for the capstone presentation.