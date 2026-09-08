import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import mediapipe as mp
import numpy as np
from keras.models import load_model
import pygame
import threading
import time

# Initialize pygame for sound
pygame.mixer.init()
alarm_sound = pygame.mixer.Sound("sound.mp3")

# Load model
cnn_model = load_model("models/drowsiness_cnn_model.h5")

# Constants
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
IMG_SIZE = 64
EAR_THRESHOLD = 0.26
PREDICTION_WINDOW = 12

# Functions
def calculate_EAR(eye_landmarks, landmarks):
    p1 = np.array([landmarks[eye_landmarks[0]].x, landmarks[eye_landmarks[0]].y])
    p2 = np.array([landmarks[eye_landmarks[1]].x, landmarks[eye_landmarks[1]].y])
    p3 = np.array([landmarks[eye_landmarks[2]].x, landmarks[eye_landmarks[2]].y])
    p4 = np.array([landmarks[eye_landmarks[3]].x, landmarks[eye_landmarks[3]].y])
    p5 = np.array([landmarks[eye_landmarks[4]].x, landmarks[eye_landmarks[4]].y])
    p6 = np.array([landmarks[eye_landmarks[5]].x, landmarks[eye_landmarks[5]].y])
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    ear = vertical / (2.0 * horizontal)
    return ear

def crop_eye_region(landmarks, eye_indices, frame):
    h, w, _ = frame.shape
    x_coords = [int(landmarks[idx].x * w) for idx in eye_indices]
    y_coords = [int(landmarks[idx].y * h) for idx in eye_indices]
    xmin = max(min(x_coords) - 7, 0)
    xmax = min(max(x_coords) + 7, w)
    ymin = max(min(y_coords) - 7, 0)
    ymax = min(max(y_coords) + 7, h)
    if xmax - xmin < 10 or ymax - ymin < 10:
        return None
    eye_img = frame[ymin:ymax, xmin:xmax]
    eye_gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    eye_resized = cv2.resize(eye_gray, (IMG_SIZE, IMG_SIZE))
    return eye_resized

def preprocess_eye_for_cnn(eye_img):
    eye_norm = eye_img / 255.0
    return eye_norm.reshape(1, IMG_SIZE, IMG_SIZE, 1)

# Tkinter App Class
class DrowsinessApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DASHPRO - Drowsiness Detection")
        self.root.geometry("900x700")
        self.root.configure(bg="#000") 

        # Variables
        self.cap = None
        self.running = False
        self.alarm_on = False
        self.prediction_buffer = []
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils

        self.title_label = tk.Label(root, text="🚘DASHPRO🚘", font=("Arial", 36, "bold"), fg="#ff7b00", bg="#000")
        self.title_label.pack(pady=20)

        # Particles(will make with AI later)
        self.particles_label = tk.Label(root, text=" ", fg="#ff7b00", bg="#000", font=("Arial", 12))
        self.particles_label.pack(fill=tk.X)

        # Camera Frame 
        self.video_label = tk.Label(root, bg="#000", borderwidth=2, relief="solid", highlightbackground="#ff7b00", highlightthickness=2)
        self.video_label.pack(pady=20)

        # Buttons
        self.button_frame = tk.Frame(root, bg="#000")
        self.button_frame.pack()
        self.start_btn = tk.Button(self.button_frame, text="START DETECTION", command=self.start_detection,
                                   bg="#000", fg="#ff7b00", borderwidth=2, relief="solid", 
                                   font=("Arial", 14), padx=20, pady=10)
        self.start_btn.pack(side=tk.LEFT, padx=30)
        self.stop_btn = tk.Button(self.button_frame, text="STOP DETECTION", command=self.stop_detection,
                                  bg="#000", fg="#ff7b00", borderwidth=2, relief="solid",  
                                  font=("Arial", 14), padx=20, pady=10)
        self.stop_btn.pack(side=tk.LEFT, padx=30)

        # Alert Label
        self.alert_label = tk.Label(root, text="Awake and Alert!", fg="#00ff00", bg="#000", font=("Arial", 18))
        self.alert_label.pack(pady=20)

        # Floor Simulation (bottom of window- will be made with AI later)
        self.floor_label = tk.Label(root, text=" ", fg="#ff7b00", bg="#000", font=("Arial", 12))
        self.floor_label.pack(side=tk.BOTTOM, fill=tk.X)

    def start_detection(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            self.running = True
            threading.Thread(target=self.detect_drowsiness).start()

    def stop_detection(self):
        self.running = False
        if self.cap:
            self.cap.release()
        if self.alarm_on:
            alarm_sound.stop()
            self.alarm_on = False

    def detect_drowsiness(self):
        while self.running and self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                continue

            frame = cv2.resize(frame, (640, 480))
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    self.mp_drawing.draw_landmarks(frame, face_landmarks, mp.solutions.face_mesh.FACEMESH_TESSELATION)
                    landmarks = face_landmarks.landmark
                    left_EAR = calculate_EAR(LEFT_EYE, landmarks)
                    right_EAR = calculate_EAR(RIGHT_EYE, landmarks)
                    avg_EAR = (left_EAR + right_EAR) / 2.0

                    left_eye_img = crop_eye_region(landmarks, LEFT_EYE, frame)
                    right_eye_img = crop_eye_region(landmarks, RIGHT_EYE, frame)

                    if left_eye_img is not None and right_eye_img is not None:
                        left_input = preprocess_eye_for_cnn(left_eye_img)
                        right_input = preprocess_eye_for_cnn(right_eye_img)
                        left_prob = cnn_model.predict(left_input)[0][0]
                        right_prob = cnn_model.predict(right_input)[0][0]
                        pred_prob = (left_prob + right_prob) / 2.0

                        self.prediction_buffer.append(pred_prob > 0.5)
                        if len(self.prediction_buffer) > PREDICTION_WINDOW:
                            self.prediction_buffer.pop(0)

                        drowsy_votes = sum(self.prediction_buffer)

                        if drowsy_votes > int(PREDICTION_WINDOW * 0.6) and avg_EAR < EAR_THRESHOLD:
                            label = "Drowsy"
                            color = (0, 0, 255)
                            if not self.alarm_on:
                                self.alarm_on = True
                                alarm_sound.play()
                            self.alert_label.config(text="🚨 DROWSINESS ALERT! 🚨", fg="#ff0000")
                        else:
                            label = "Non Drowsy"
                            color = (0, 255, 0)
                            if self.alarm_on:
                                self.alarm_on = False
                                alarm_sound.stop()
                            self.alert_label.config(text="Awake and Alert!", fg="#00ff00")

                        cv2.putText(frame, f"State: {label}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            time.sleep(0.05)  

        self.cap.release()


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessApp(root)
    root.mainloop()
