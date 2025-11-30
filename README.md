# DashPro

DashPro is a driver drowsiness detection system built using a Convolutional Neural Network (CNN) model.  
It leverages Python, Deep Learning, OpenCV, and other libraries, with a Tkinter-based UI to provide a desktop application experience.

---

## Features
- CNN-based Drowsiness Detection using eye aspect ratio (EAR).
- Monitors driver’s eyes in real-time via OpenCV.
- Alerts when EAR < 0.26:
  - Status updates on the Tkinter display (Drowsy).
  - Audio alert played via pygame.
- Simple and interactive Tkinter UI.
- Virtual environment setup for reproducibility.

---

## Project Structure
DashPro/
│── .venv/              # Python virtual environment
│── drowsy/             # Secondary environment
│── data/               # Dataset link (see readme.txt)
│── models/             # Trained CNN model (.h5)
│── notebooks/          # Jupyter notebooks for experiments
│── src/                # Application source code
│   ├── script.py       # Main detection logic
│   ├── style.css
│── requirements.txt    # Dependencies with versions
│── sound.mp3           # Alert audio

---

## Installation

1. Clone the Repository
   git clone https://github.com/devansht-2/DashPro.git
   cd DashPro

2. Setup Virtual Environment
   python -m venv .venv
   source .venv/bin/activate   # Linux/Mac
   .venv\Scripts\activate      # Windows

3. Install Dependencies
   pip install -r requirements.txt

Important: Install only the specified versions of libraries mentioned in requirements.txt.

---

## Usage

1. Update all file directories in the code as per your local setup.
2. Run the main script:
   python src/script.py
3. The Tkinter app will launch:
   - Displays driver status (Active / Drowsy).
   - Plays an alert sound when drowsiness is detected.

---

## Dataset

- Dataset is available on Kaggle.com.
- Open the data/readme.txt file — it contains the link to the dataset.
- Download and place the dataset in the data/ folder before running the app.

---

## Requirements
- Python 3.8+
- TensorFlow / Keras
- OpenCV
- NumPy, Pandas
- Tkinter
- pygame

---


## License
This project is licensed under the MIT License — feel free to use and modify.

---
