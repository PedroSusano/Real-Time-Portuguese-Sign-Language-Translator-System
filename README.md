# Real-Time Sign Language Translation System 🤟🤖

An end-to-end Computer Vision and Deep Learning system designed to capture, process, and translate sign language gestures from video streams in real time. 

This project utilizes **MediaPipe** for multi-modal landmark extraction, normalizes spatial alignment dynamically, leverages uniform temporal sampling, and uses a stacked **LSTM (Long Short-Term Memory)** architecture built with **TensorFlow/Keras** to classify sequence data. Interfaces are built using **Gradio** and **OpenCV** for live web-app inference.

---

## 🏗️ Architecture & Technical Pipeline

The project is structured around 4 major pillars:

```text
[ Webcam / Video Input ] 
       │
       ▼
[ MediaPipe Framework ] ──► Extracts 2D/3D Landmarks (Hands + Body Pose)
       │
       ▼
[ Data Pipeline ] ───────► Spatial Normalization & Uniform Temporal Sampling (30 frames)
       │
       ▼
[ Deep Learning LSTM ] ──► Sequential Multi-class Classification (Softmax output)
       │
       ▼
[ Gradio Interface ] ────► Real-Time Sliding Window Video Inference & UI
```


### 1. Multi-Modal Feature Extraction & Spatial Normalization
* **Keypoint Extraction:** Using `MediaPipe Hands` and `MediaPipe Pose`, the system extracts 21 landmarks per hand ($21 \times 3 \text{ coords} = 63$) and 33 body landmarks ($33 \times 3 = 99$). In total, a combined vector of **225 normalized features** is extracted per frame.
* **Spatial Invariance:** To make the model invariant to the user's distance and absolute positioning relative to the camera, landmarks are dynamically normalized using a reference point (the user's left shoulder, or the first available landmark).

### 2. Temporal Data Engineering
* **Uniform Sampling:** LSTMs require fixed-size structural inputs, but raw gesture videos vary in duration. To solve this, a custom algorithmic sampling function (`amostragem_uniforme`) was designed:
  * **Longer videos:** Downsampled via uniform linear spacing (`np.linspace`).
  * **Shorter videos:** Padded via frame-replication of the last sequence state.
* **Input Window:** Every sequence is adjusted exactly to a length of **30 frames**.

### 3. Deep Learning Sequence Modeling
The system trains a sequence-to-label **LSTM network** capable of capturing historical context and temporal patterns across the 30-frame timeline:
* **Layer 1:** LSTM (128 units, returning full sequences) + **Dropout (0.3)** to robustly prevent overfitting.
* **Layer 2:** LSTM (64 units) capturing abstract high-level temporal features.
* **Layer 3:** Dense Layer (64 neurons, ReLU) + Dense Output Layer using **Softmax** activation for multi-class categorical distribution.

### 4. Interactive Live Deployment
* **Sliding Window Real-Time Inference:** Implemented using a double-ended queue (`collections.deque` with `maxlen=30`). The system continuously process camera frames, appends new keypoint arrays, and applies inference via a continuous sliding window.
* **Gradio UI:** Features two intuitive applications:
  1. `Gradio_Tempo_Real.py`: Continuous webcam prediction tracking stream states via iterative callbacks.
  2. `Gradio_vídeo.py`: File processing capability returning frame-by-frame text logs.

---

## 📁 Repository Structure

* `coletar_dados_corpo_maos.py` — Multi-modal data acquisition utility via OpenCV to record and build your custom `.npy` dataset.
* `treinar_lstm_corpo_maos.py` — The core pipeline for categorical encoding, uniform sequence data reshaping, model building, and compilation.
* `reconhecer_gestos_corpo_maos.py` — Independent desktop-based webcam simulation running real-time frame overlays.
* `Gradio_Tempo_Real.py` — Live UI application tracking sliding-window streaming inputs inside browsers.
* `Gradio_vídeo.py` — Batch processing interface allowing users to upload or record video files for evaluation.

---

## 🚀 How to Run

### 1. Install Dependencies
Make sure you have Python 3.9+ installed, then run:
```bash
pip install opencv-python mediapipe numpy scikit-learn tensorflow gradio
2. Collect Custom Gestures
To gather data for training your own signs, execute the extraction script:

Bash
python coletar_dados_corpo_maos.py
Type the gesture name (e.g., Hello).

Press s to start/stop recording a clip. It will auto-save sequences inside dados_gestos_pose_hands/.

3. Train the Network
Once you have enough samples per sign, run the training pipeline to generate the model architecture:

Bash
python treinar_lstm_corpo_maos.py
This yields modelo_lstm_pose_hands.h5 and classes.npy.

4. Deploy Interface
Launch the real-time application in your local host browser:

Bash
python Gradio_Tempo_Real.py
🛠️ Key Technologies Used
Python (Core Environment)

TensorFlow / Keras (Deep Learning Network)

MediaPipe (Real-time Perception Framework)

OpenCV (Image Manipulation & Camera Handlers)

Gradio (Web UI Engine)

Scikit-Learn (Label Encoding & Machine Learning Tools)