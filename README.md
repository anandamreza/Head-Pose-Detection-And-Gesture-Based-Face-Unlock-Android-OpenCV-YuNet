# Head Pose Detection & Gesture-Based Face Unlock (Android + OpenCV YuNet)
A mobile application that performs real-time head pose detection on Android using OpenCV, YuNet (ONNX), and solvePnP-based pose estimation.
The system tracks five facial landmarks, computes pitch–yaw–roll orientation, and classifies head movements into multiple labels.
A gesture-based face unlock feature is also implemented using a predefined sequence of head movements.

---

## Features
- Real-time face detection using OpenCV YuNet (ONNX)
- Five-point facial landmark extraction
- Head pose estimation using solvePnP (ITERATIVE, EPNP, AP3P, P3P fallback)
- Automatic baseline calibration
- Smoothing filter for stable angle output
- Classification into: Center, Up, Down, Left, Right, Tilt Left, Tilt Right
- Proper mirroring for front camera
- Head-movement unlock pattern
- On-screen debug overlay (FPS, angles, direction)

---

## System Overview
1. Camera frames are captured using CameraBridgeViewBase.
2. Frames are converted from RGBA → BGR and mirrored if using the front camera.
3. YuNet detects the face and returns 5 facial landmarks.
4. Landmarks are mapped to a simplified 3D head model.
5. solvePnP calculates head rotation (pitch, yaw, roll).
6. Orientation is smoothed and calibrated to the user's neutral pose.
7. Head direction is classified using threshold-based rules.
8. Gesture unlock checks a predefined sequence of head movements.

---

## Head Direction Classification

| Direction    | Rule                         |
|--------------|------------------------------|
| Up           | pitch > threshold            |
| Down         | pitch < -threshold           |
| Right        | yaw > threshold              |
| Left         | yaw < -threshold             |
| Tilt Right   | roll > threshold             |
| Tilt Left    | roll < -threshold            |
| Center       | within normal range          |

---

## Gesture-Based Face Unlock
A simple head-gesture unlock system using a sequence such as:
**Up → Right → Left → Down**  
A state machine checks each step and unlocks upon a correct sequence.

---

## Performance Evaluation
- Total test samples: 210  
- Correct predictions: 151  
- Overall accuracy: **71.9%**

YuNet detection still works in low-light conditions, but direction-classification accuracy was **not evaluated under low light**.
