# Face Detection & Recognition System

## Description
This project implements a real-time face detection and recognition system using OpenCV and a pretrained face embedding model.

## Features
- Detects faces using webcam
- Recognizes known faces
- Labels unknown faces
- Handles multiple faces
- Allows adding new people dynamically

## Technologies Used
- Python
- OpenCV
- face_recognition (dlib-based)
- NumPy

## Folder Structure
- known_faces/: Stores images of known people
- add_face.py: Script to register new faces
- recognize.py: Main recognition system

## How to Run

1. Install dependencies

2. Add new faces

3. Run recognition

## Notes
- Uses pretrained face embedding model
- No training from scratch
- Recognition based on cosine distance comparison
