```markdown
# Real-Time Micro-Expression Analysis Engine (V1)

A custom-built, deep learning computer vision application designed to analyze facial micro-expressions in real-time. By leveraging a custom Convolutional Neural Network (CNN) and OpenCV, the engine processes live webcam feeds to classify a subject's facial stress state into three distinct psychological categories: **Truthful, Neutral, or Deceptive.**

This project was built and trained entirely from scratch locally on an Apple Silicon (M1) CPU.

## 🧠 The Dataset (FER-2013 Psychological Remapping)

Version 1 is powered by a heavily modified version of the **FER-2013 (Facial Expression Recognition)** dataset, consisting of approximately 25,000 grayscale images. 

Because standard datasets do not label "Deception," the FER-2013 data was programmatically re-mapped based on baseline psychological stress responses:

* **Truthful (Baseline Relaxed):** Mapped from the original `Happy` category. Represents a relaxed, congruent, or positively engaged facial state.
* **Neutral (Resting Baseline):** Mapped directly from the original `Neutral` category. Represents a baseline resting face with no significant muscle actuation.
* **Deceptive (Cognitive Load / Stress):** Aggregated from the `Angry`, `Disgust`, `Fear`, `Sad`, and `Surprise` categories. In interrogation theory, sudden flashes of these negative/high-arousal emotions (when incongruent with the context) often indicate concealed stress, fear of detection, or cognitive overload.

## 🏗 Architecture & Tech Stack

Instead of using a pre-trained model like ResNet or YOLO, the underlying brain is a **Custom 3-Layer Sequential CNN** built with TensorFlow/Keras.

* **Frameworks:** TensorFlow 2.15, Keras, OpenCV, NumPy
* **Model Architecture:** * 3x `Conv2D` + `MaxPooling2D` feature extraction layers.
    * 1x `Flatten` layer feeding into a 128-neuron `Dense` layer.
    * `Softmax` output layer distributing confidence across the 3 target categories.
* **Optimization:** Adam Optimizer, Sparse Categorical Crossentropy.
* **Vision Pipeline:** OpenCV Haar Cascades (`haarcascade_frontalface_default.xml`) for real-time bounding box extraction and localized tensor conversion.

## 🚀 Installation & Usage

**1. Clone the repository:**
```bash
git clone [https://github.com/YourUsername/your-repo-name.git](https://github.com/YourUsername/your-repo-name.git)
cd your-repo-name

```

**2. Set up the virtual environment:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

```

**3. Install dependencies:**

```bash
pip install tensorflow opencv-python numpy

```

**4. Run the Live Engine:**

```bash
python realtime_detector.py

```

*Note: Press `q` on your keyboard to safely close the webcam window.*

## ⚠️ Limitations (The "Duping Delight" Flaw)

While V1 successfully identifies high-stress micro-expressions, it shares a common vulnerability with standard polygraph tests: it relies heavily on the `Happy` = `Truthful` mapping. It can be bypassed by trained subjects or individuals experiencing **"Duping Delight"** (a genuine smile caused by the thrill of successfully lying), as the system currently does not differentiate between Duchenne (genuine) and Non-Duchenne (fake) smiles.

## 🔮 Future Roadmap (V2)

The next iteration will move away from static image classification and transition into temporal/video analysis to combat the limitations of V1:

* **Dense Optical Flow:** Transitioning training data to the **CASME II** high-speed video dataset to track the velocity of specific muscle twitches over time.
* **FACS (Facial Action Coding System):** Implementing Google MediaPipe to track specific Action Units (e.g., isolating AU12 vs AU6 to detect fake smiles).
* **rPPG (Remote Photoplethysmography):** Tracking micro-fluctuations in facial pixel color to estimate human heart rate (BPM) purely through the webcam feed.

```

```
