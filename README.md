# Fatigue and Attention Monitoring via Computer Vision

AILab: Computer Vision & Natural Language Processing project focused on real-time fatigue and attention monitoring through computer vision techniques based on human face analysis (eyes, mouth and head position), followed by an experimental evaluation of models using visual, temporal and contextual features.

## Setup

### Download the MediaPipe model

The `face_landmarker.task` model file is not included in the repository (~29 MB).
Download it once into the `models/` folder before running the project:

```bash
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

> Requires **MediaPipe ≥ 0.10.x** (Tasks API).

## Project Structure

- `src/`: Source code for the project.
- `data/`: Dataset used for training and evaluation.
- `models/`: Trained models for fatigue and attention detection.
- `plots/`: Experimental results and evaluation metrics.


- Matteo Lanzillo
