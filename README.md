# Multimodal Surveillance Framework for Suspicious Behaviour Detection

**An AI-powered video surveillance system that identifies potentially suspicious or theft-like activities using computer vision, pose estimation, and rule-based intent reasoning.**



##  Project Overview

Traditional surveillance systems depend heavily on continuous human monitoring, making it difficult to identify subtle suspicious activities such as concealment gestures and repeated hand-to-body interactions.

This project introduces a **Multimodal Surveillance Framework** that analyzes human movements and behavioural patterns over time to distinguish normal activities from potentially suspicious behaviour.

The system combines **OpenCV-based person detection, MediaPipe pose estimation, and rule-based behavioural reasoning** to analyze video footage and generate visual and audio alerts when suspicious activity is identified.



##  Key Features

- **Human Detection:** Detects individuals in video frames using **HOG (Histogram of Oriented Gradients)** and **SVM (Support Vector Machine)**.
- **Pose Estimation:** Extracts human skeletal landmarks using **MediaPipe**.
- **Action Recognition:** Analyzes body movements and identifies suspicious micro-actions.
- **Intent Reasoning:** Evaluates sequences of actions using lightweight rule-based logic.
- **Behaviour Classification:** Classifies activities into **Normal Behaviour** and **Theft-Suspected Behaviour**.
- **Visual Alerts:** Displays bounding boxes, action labels, and warning messages.
- **Audio Alerts:** Generates an alarm beep when suspicious behaviour is detected.
- **Web Interface:** Provides a **Flask-based interface** for video submission and result visualization.



## System Architecture

The system follows a **five-stage processing pipeline**:

1. **Video Acquisition and Preprocessing**
2. **Person Detection**
3. **Pose-Based Action Recognition**
4. **Intent Reasoning and Behaviour Classification**
5. **Alert Generation and Visualization**



## Methodology

### **1. Video Acquisition and Preprocessing**

- Accepts video input through the **web interface**.
- Extracts video frames using **OpenCV**.
- Prepares frames for subsequent detection and behavioural analysis.

### **2. Person Detection Using HOG and SVM**

- Uses the **Histogram of Oriented Gradients (HOG)** descriptor to extract gradient-based features.
- Uses a **Support Vector Machine (SVM)** classifier to identify human regions.
- Generates **bounding boxes** around detected individuals.
- Focuses subsequent processing on detected human regions.

### **3. Pose-Based Action Recognition**

- Uses **MediaPipe** for human pose estimation.
- Extracts **skeletal keypoints** representing important body joints, including wrists, arms, and torso.
- Analyzes spatial positions and movement patterns.

**Suspicious movements analyzed include:**

- **Hand-to-pocket transitions**
- **Repeated hand-to-body interactions**
- **Concealment-like movements**
- **Irregular hand movements near the torso**
- **Unusual movement patterns**

### 4. Intent Reasoning and Behaviour Classification

The system uses a **lightweight rule-based reasoning engine** to evaluate sequences of detected actions.

Instead of making decisions from individual frames, it accumulates **behavioural evidence over time**.

The system identifies two behavioural states:

- **Normal Behaviour:** No sufficient suspicious pattern is identified.
- **Theft-Suspected Behaviour:** A sequence of movements satisfies the suspicious-behaviour conditions.

This approach helps distinguish ordinary movements from potentially suspicious activities.

### **5. Alert Generation and Visualization**

The final classification is communicated through the **web interface**.

- Displays **bounding boxes** around detected individuals.
- Shows **action labels and behavioural status**.
- Generates a **visual warning** when suspicious behaviour is detected.
- Triggers an **audio beep** to draw attention.
- Displays normal activity without unnecessary alerts.
<img width="371" height="355" alt="image" src="https://github.com/user-attachments/assets/bce1f485-a297-4ff8-a238-d507dcefd792" />

**System Output:** The screenshot illustrates the web-based interface of the Suspicious Behaviour Detection System, showing how uploaded video footage is processed to identify potentially suspicious activities. The system highlights detected individuals, displays behavioural analysis results, and generates visual alerts for theft-suspected actions.
