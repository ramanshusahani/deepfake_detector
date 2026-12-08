# Deepfake Detection System

This project is a student capstone tool designed to detect deepfake images and short videos.
It uses computer vision techniques to locate human faces in media files.
Deep learning models examine the extracted face images to spot digital manipulation artifacts.
Results are averaged across multiple video frames to produce a reliable overall prediction.
A simple web interface lets users upload media and immediately see if it is real or fake.

## Requirements
- **Python 3.11** is required.

## Installation (Mac)

1. Open your terminal in the project directory and activate the virtual environment:
```bash
source venv/bin/activate
```

2. Upgrade pip and install the dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## How to Run

1. Test the configuration and hardware detection:
```bash
python src/config.py
```

2. Start the web application:
```bash
streamlit run app/main.py
```
