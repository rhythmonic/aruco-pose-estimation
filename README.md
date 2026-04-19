# ArUco Pose Estimation & Tracking

## Overview
This project implements a real-time pose estimation system using ArUco markers and OpenCV.  
The system detects markers, estimates their 3D position and orientation, and selects the closest marker for simple behavior control.

## Features
- Camera calibration (performed offline)
- ArUco marker detection
- Pose estimation (rvec, tvec)
- Closest marker selection
- Basic behavior logic (movement decisions)

## Tech Stack
- Python
- OpenCV
- NumPy

## Project Structure
- cameracalibration.py → camera calibration
- arucobackend.py → marker detection + pose estimation
- analysis.py → behavior and decision logic

## How to Run
```bash
pip install -r requirements.txt
python analysis.py
