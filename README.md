# Suspicious Behaviour Detection Using Computer Vision and Pose-Based Action Analysis

## Overview

Suspicious Behaviour Detection is a video-based surveillance system designed to identify potentially suspicious human activities from video footage using **Computer Vision, Human Pose Estimation, and Rule-Based Intent Reasoning**.

The system analyzes uploaded video clips frame by frame, detects people, recognizes their actions using body pose information, and aggregates the detected actions to infer whether the observed behaviour may be suspicious.

Based on the final analysis, the system generates an **automated alert** and produces an **annotated video** displaying detected individuals and their corresponding action labels.

The goal is to support surveillance monitoring by providing an additional layer of automated behavioural analysis rather than relying entirely on manual video inspection.

## Key Features

- **Video Upload:** Upload video footage through a Flask-based web interface.
- **Human Detection:** Detect people in video frames using the Histogram of Oriented Gradients (HOG) person detector.
- **Pose-Based Action Recognition:** Analyze human body landmarks using MediaPipe Pose to identify actions.
- **Frame-Level Analysis:** Process video frames individually and collect recognized actions throughout the video.
- **Behaviour Aggregation:** Combine detected actions to understand the overall sequence of activities.
- **Intent Reasoning:** Apply rule-based reasoning to interpret aggregated actions and determine a behaviour category.
- **Automated Alert Generation:** Generate descriptive alerts based on the final behaviour classification.
- **Video Annotation:** Display bounding boxes and action labels on the processed video.
- **Processed Video Output:** View the annotated video through the web application.

## System Architecture and Workflow

The system follows a multi-stage processing pipeline:

### 1. Video Input

Users upload surveillance footage through the **Flask web application**. The uploaded video is stored and passed to the video analysis pipeline.

### 2. Human Detection Using HOG

The **Histogram of Oriented Gradients (HOG)** technique is used for human detection.

- Extracts gradient and edge information from image regions.
- Uses the HOG-based person detector to identify human subjects.
- Returns bounding-box coordinates around detected individuals.

This helps identify where people are present in the video frames.

### 3. Human Pose Estimation and Action Recognition

**MediaPipe Pose** is used to analyze human body posture and movement.

- Extracts human body landmarks.
- Examines the spatial relationships between body keypoints.
- Uses pose information to classify frame-level actions through the `PoseActionDetector` module.

This provides additional behavioural information beyond simply detecting the presence of a person.

### 4. Frame-Level Action Aggregation

Actions identified across individual frames are collected into a sequence.

Instead of making a final decision from a single frame, the system considers the accumulated action information across the video.

This helps provide context for subsequent behaviour analysis.

### 5. Intent Reasoning

The collected actions are passed to a **Rule-Based Intent Reasoning Module**.

The `decide_intent()` function analyzes the action sequence and determines a behaviour category along with supporting information.

This stage connects individual action predictions to a broader behavioural interpretation.

### 6. Automated Alert Generation

The final behaviour category and its associated information are passed to the alert generation module.

The `generate_alert()` function creates a descriptive alert based on the analysis result.

### 7. Video Annotation and Output

The system annotates the processed video with:

- **Human Detection Bounding Boxes**
- **Frame-Level Action Labels**
- **Behaviour Analysis Results**

The processed video and generated alert are then presented through the Flask web application.
