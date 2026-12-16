# 🤟 Real-Time Sign Language Recognition

A machine learning-based application that recognizes static sign language alphabet gestures using a webcam and converts them into text and speech.

The project uses **Python, MediaPipe, OpenCV, and Random Forest** to detect hand landmarks and classify hand gestures. A Streamlit-based web interface is used to display predictions and support word and sentence formation.

## 📌 Project Overview

Communication can be challenging for people who use sign language, especially when communicating with people who do not understand it.

This project aims to make communication easier by recognizing hand gestures representing English alphabets and converting them into readable text and spoken output.

The system captures hand gestures through a webcam, extracts hand landmark coordinates, and uses a trained Random Forest classifier to predict the corresponding alphabet.

**Note:** This project currently focuses on static alphabet recognition. It is not a complete sign language translation system.

## ✨ Features

- Real-time hand detection using a webcam.
- Hand landmark extraction using MediaPipe.
- Recognition of 24 static English alphabet gestures.
- Random Forest machine learning classification.
- Majority voting to improve prediction stability.
- Confidence-based prediction filtering.
- Real-time alphabet prediction.
- Word and sentence formation.
- Text-to-speech functionality.
- Streamlit-based user interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand detection and landmark extraction |
| NumPy | Numerical operations |
| Pandas | Dataset handling and preprocessing |
| Scikit-learn | Random Forest model training |
| Joblib | Saving and loading the trained model |
| Streamlit | Web application interface |
| Streamlit-WebRTC | Real-time webcam streaming |
| Pyttsx3 | Text-to-speech conversion |

## 🧠 Machine Learning Approach

The project uses a **Random Forest Classifier**, a supervised machine learning algorithm.

### 1. Hand Detection

MediaPipe detects a hand in the webcam frame and identifies 21 hand landmarks.

### 2. Feature Extraction

Each hand contains 21 landmarks, and every landmark has three coordinates:

- X-coordinate
- Y-coordinate
- Z-coordinate

Therefore, the system extracts:

**21 × 3 = 63 features per hand gesture.**

### 3. Dataset Collection

Hand landmark coordinates are collected and stored in a CSV file along with their corresponding alphabet labels.

### 4. Model Training

The collected dataset is divided into training and testing sets.

A Random Forest classifier is trained using the extracted landmark coordinates.

### 5. Prediction

The trained model predicts the alphabet corresponding to the detected hand gesture.

### 6. Majority Voting

The system uses the last 10 predictions to reduce sudden changes in predicted alphabets.

### 7. Confidence Filtering

A confidence threshold of 70% is used to filter uncertain predictions.

## 🔤 Supported Alphabets

The project supports 24 static English alphabet gestures:

**A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y**

The letters **J and Z** are excluded because their standard ASL gestures involve movement.

## 📂 Project Structure

```text
Sign_Lang_Det/
│
├── dataset/
│   ├── landmarks.csv
│   └── landmarks_backup.csv
│
├── models/
│   └── sign_language_model.pkl
│
├── hand_detection.py
├── collect_data.py
├── check_dataset.py
├── train_model.py
├── recognize.py
├── app.py
│
├── test_camera.py
├── test_setup.py
├── test_speech.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

Make sure you have the following installed:

- Python 3.12
- pip
- Git
- VS Code (recommended)
- A working webcam

### Step 1: Clone the Repository

```bash
git clone https://github.com/NupurDimri/SignLangRecognition.git
```

### Step 2: Navigate to the Project Directory

```bash
cd SignLangRecognition
```

### Step 3: Create a Virtual Environment

```bash
py -3.12 -m venv venv312
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv312\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 How to Run the Project

### Option 1: Run Hand Detection

To test hand detection independently:

```bash
python hand_detection.py
```

A webcam window will open and display the detected hand landmarks.

Press **Q** to close the window.

### Option 2: Collect Dataset

To collect hand landmark samples:

```bash
python collect_data.py
```

Follow the instructions displayed by the collection program.

The collected landmark coordinates are stored in:

```text
dataset/landmarks.csv
```

### Option 3: Verify Dataset

Run:

```bash
python check_dataset.py
```

This script checks the dataset shape, alphabet-wise sample counts, and missing values.

### Option 4: Train the Machine Learning Model

Run:

```bash
python train_model.py
```

The script:

1. Loads the landmark dataset.
2. Separates input features and target labels.
3. Splits the dataset into training and testing sets.
4. Trains the Random Forest classifier.
5. Evaluates the model.
6. Saves the trained model.

The trained model is saved as:

```text
models/sign_language_model.pkl
```

### Option 5: Run Real-Time Recognition

Run:

```bash
python recognize.py
```

The application uses the webcam to recognize hand gestures and display predicted alphabets.

It also supports word formation and text-to-speech functionality.

### Option 6: Run the Streamlit Web Application

Start the Streamlit application using:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Allow webcam access when prompted and start the live camera stream.

The web application displays recognized alphabets and provides controls for forming text and converting it into speech.

## 📝 Word and Sentence Formation

The system recognizes one alphabet gesture at a time.

For example, to form the word **CAT**:

1. Show the hand gesture for C.
2. Add the recognized letter.
3. Show the hand gesture for A.
4. Add the recognized letter.
5. Show the hand gesture for T.
6. Add the recognized letter.

The generated text will display:

```text
CAT
```

Use the Space control to separate words and the Speak Text feature to hear the generated text.

## 📊 Model Evaluation

The Random Forest model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

These evaluation metrics help measure how effectively the model classifies different alphabet gestures.

## 🔮 Future Improvements

- Support dynamic gestures such as J and Z.
- Improve recognition accuracy across different users and lighting conditions.
- Add automatic letter detection and word formation.
- Implement word suggestions and sentence correction.
- Support additional sign language gestures.
- Improve the user interface and real-time interaction.
- Explore continuous sign language recognition.

## ⚠️ Limitations

- The current system recognizes static alphabet gestures only.
- It does not understand complete sign language grammar or sentence structure.
- Recognition performance can vary depending on lighting, hand position, camera quality, and gesture clarity.
- Word formation currently requires individual alphabet recognition.
- The model requires further testing with different users and environments.

## 👩‍💻 Author

**Nupur Dimri**

GitHub: [@NupurDimri](https://github.com/NupurDimri)

## 📄 License

This project is developed for educational and academic purposes.

---

⭐ If you find this project interesting, consider giving the repository a star!
