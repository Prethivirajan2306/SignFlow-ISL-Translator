
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import joblib
import customtkinter as ctk
import pyttsx3
import threading
from PIL import Image
from PIL import ImageTk
from collections import deque

# ---------------- CONFIGURATION ----------------

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DEVICE = torch.device("cpu")

# ---------------- LOAD MODEL ----------------

scaler = joblib.load("deep_model/scaler.pkl")
encoder = joblib.load("deep_model/label_encoder.pkl")
classes = encoder.classes_

class ISLNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

model = ISLNet(63, len(classes)).to(DEVICE)
model.load_state_dict(
    torch.load(
        "deep_model/best_model.pt",
        map_location=DEVICE,
        weights_only=True
    )
)
model.eval()

# ---------------- MEDIAPIPE ----------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- TRANSLATIONS ----------------

translations = {
    "hello": {
        "English": "Hello",
        "Tamil": "வணக்கம்",
        "Hindi": "नमस्ते",
        "Telugu": "హలో",
        "Malayalam": "നമസ്കാരം",
        "Kannada": "ನಮಸ್ಕಾರ"
    },
    "no": {
        "English": "No",
        "Tamil": "இல்லை",
        "Hindi": "नहीं",
        "Telugu": "కాదు",
        "Malayalam": "ഇല്ല",
        "Kannada": "ಇಲ್ಲ"
    },
    "sorry": {
        "English": "Sorry",
        "Tamil": "மன்னிக்கவும்",
        "Hindi": "माफ़ कीजिए",
        "Telugu": "క్షమించండి",
        "Malayalam": "ക്ഷമിക്കണം",
        "Kannada": "ಕ್ಷಮಿಸಿ"
    },
    "thankyou": {
        "English": "Thank you",
        "Tamil": "நன்றி",
        "Hindi": "धन्यवाद",
        "Telugu": "ధన్యవాదాలు",
        "Malayalam": "നന്ദി",
        "Kannada": "ಧನ್ಯವಾದಗಳು"
    },
    "yes": {
        "English": "Yes",
        "Tamil": "ஆம்",
        "Hindi": "हाँ",
        "Telugu": "అవును",
        "Malayalam": "അതെ",
        "Kannada": "ಹೌದು"
    }
}

# ---------------- APPLICATION ----------------

class ISLTranslator(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("ISL Translator - Deep Learning")
        self.geometry("1200x760")
        self.minsize(1000, 650)

        self.cap = None
        self.camera_running = False
        self.current_sign = ""
        self.last_spoken = ""
        self.history = deque(maxlen=8)
        self.photo = None

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", 150)

        self.create_interface()

        self.protocol("WM_DELETE_WINDOW", self.close_app)

    # ---------------- UI ----------------

    def create_interface(self):

        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        # HEADER

        header = ctk.CTkFrame(self, corner_radius=0, height=75)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        title = ctk.CTkLabel(
            header,
            text="🤟 ISL TRANSLATOR",
            font=("Arial", 28, "bold")
        )
        title.grid(row=0, column=0, padx=25, pady=18, sticky="w")

        subtitle = ctk.CTkLabel(
            header,
            text="AI Powered Sign Language Recognition",
            font=("Arial", 13)
        )
        subtitle.grid(row=0, column=1, padx=25)

        # LEFT PANEL

        left = ctk.CTkFrame(self, corner_radius=15)
        left.grid(
            row=1, column=0,
            padx=15, pady=15,
            sticky="nsew"
        )
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            left,
            text="LIVE CAMERA",
            font=("Arial", 20, "bold")
        ).grid(row=0, column=0, pady=15)

        self.camera_label = ctk.CTkLabel(
            left,
            text="Camera is stopped\n\nClick START CAMERA",
            font=("Arial", 18),
            fg_color="#202938",
            corner_radius=12
        )
        self.camera_label.grid(
            row=1, column=0,
            padx=15, pady=10,
            sticky="nsew"
        )

        self.camera_button = ctk.CTkButton(
            left,
            text="START CAMERA",
            height=45,
            font=("Arial", 16, "bold"),
            command=self.toggle_camera
        )
        self.camera_button.grid(
            row=2, column=0,
            padx=30, pady=20,
            sticky="ew"
        )

        # RIGHT PANEL

        right = ctk.CTkFrame(self, corner_radius=15)
        right.grid(
            row=1, column=1,
            padx=15, pady=15,
            sticky="nsew"
        )

        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right,
            text="RECOGNITION",
            font=("Arial", 20, "bold")
        ).grid(row=0, column=0, pady=(20, 10))

        self.sign_label = ctk.CTkLabel(
            right,
            text="Waiting...",
            font=("Arial", 30, "bold"),
            text_color="#38BDF8"
        )
        self.sign_label.grid(row=1, column=0, pady=10)

        self.confidence_label = ctk.CTkLabel(
            right,
            text="Confidence: --",
            font=("Arial", 14)
        )
        self.confidence_label.grid(row=2, column=0, pady=5)

        ctk.CTkLabel(
            right,
            text="SELECT LANGUAGE",
            font=("Arial", 16, "bold")
        ).grid(row=3, column=0, pady=(25, 8))

        self.language = ctk.StringVar(value="Tamil")

        self.language_menu = ctk.CTkOptionMenu(
            right,
            values=[
                "English",
                "Tamil",
                "Hindi",
                "Telugu",
                "Malayalam",
                "Kannada"
            ],
            variable=self.language,
            command=self.change_language,
            height=40
        )
        self.language_menu.grid(
            row=4, column=0,
            padx=30, pady=5,
            sticky="ew"
        )

        ctk.CTkLabel(
            right,
            text="TRANSLATED OUTPUT",
            font=("Arial", 16, "bold")
        ).grid(row=5, column=0, pady=(25, 8))

        self.translation_label = ctk.CTkLabel(
            right,
            text="Your translation appears here",
            font=("Arial", 25, "bold"),
            text_color="#4ADE80",
            wraplength=350
        )
        self.translation_label.grid(
            row=6, column=0,
            padx=15, pady=10
        )

        self.speak_button = ctk.CTkButton(
            right,
            text="🔊 SPEAK",
            height=42,
            command=self.speak_translation
        )
        self.speak_button.grid(
            row=7, column=0,
            padx=30, pady=10,
            sticky="ew"
        )

        ctk.CTkLabel(
            right,
            text="RECOGNITION HISTORY",
            font=("Arial", 16, "bold")
        ).grid(row=8, column=0, pady=(25, 8))

        self.history_label = ctk.CTkLabel(
            right,
            text="No signs recognized yet",
            font=("Arial", 13),
            justify="left"
        )
        self.history_label.grid(
            row=9, column=0,
            padx=20, pady=10
        )

        self.status_label = ctk.CTkLabel(
            self,
            text="● SYSTEM READY",
            text_color="#4ADE80",
            font=("Arial", 13, "bold")
        )
        self.status_label.grid(
            row=2, column=0, columnspan=2,
            pady=8
        )

    # ---------------- CAMERA ----------------

    def toggle_camera(self):

        if not self.camera_running:

            self.cap = cv2.VideoCapture(0)

            if not self.cap.isOpened():
                self.status_label.configure(
                    text="Camera could not be opened",
                    text_color="red"
                )
                self.cap.release()
                self.cap = None
                return

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.camera_running = True

            self.camera_button.configure(text="STOP CAMERA")
            self.status_label.configure(
                text="● CAMERA RUNNING",
                text_color="#4ADE80"
            )

            self.update_camera()

        else:
            self.stop_camera()

    def stop_camera(self):

        self.camera_running = False

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.camera_button.configure(text="START CAMERA")
        self.camera_label.configure(
            image=None,
            text="Camera is stopped\n\nClick START CAMERA"
        )
        self.photo = None

        self.status_label.configure(
            text="● CAMERA STOPPED",
            text_color="orange"
        )

    # ---------------- PREDICTION ----------------

    def predict_sign(self, landmarks):

        features = np.array(
            [p.x for p in landmarks] +
            [p.y for p in landmarks] +
            [p.z for p in landmarks],
            dtype=np.float32
        ).reshape(1, -1)

        scaled = scaler.transform(features)

        with torch.no_grad():

            tensor = torch.tensor(
                scaled,
                dtype=torch.float32
            )

            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        return (
            classes[predicted.item()],
            confidence.item()
        )

    # ---------------- UPDATE CAMERA ----------------

    def update_camera(self):

        if not self.camera_running:
            return

        success, frame = self.cap.read()

        if not success:
            self.status_label.configure(
                text="Unable to read camera",
                text_color="red"
            )
            self.stop_camera()
            return

        frame = cv2.flip(frame, 1)
        frame = cv2.convertScaleAbs(
            frame,
            alpha=1.2,
            beta=35
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            sign, confidence = self.predict_sign(
                hand.landmark
            )

            if confidence >= 0.80:

                if sign != self.current_sign:

                    self.current_sign = sign

                    self.history.append(sign)

                    self.update_history()

                self.sign_label.configure(
                    text=sign.upper()
                )

                self.confidence_label.configure(
                    text=f"Confidence: {confidence * 100:.2f}%"
                )

                self.update_translation()

            else:

                self.sign_label.configure(
                    text="UNCERTAIN"
                )

                self.confidence_label.configure(
                    text=f"Confidence: {confidence * 100:.2f}%"
                )

        else:

            self.sign_label.configure(
                text="SHOW YOUR HAND"
            )

            self.confidence_label.configure(
                text="Confidence: --"
            )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame)

        image.thumbnail((720, 480))

        self.photo = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=image.size
        )

        self.camera_label.configure(
            image=self.photo,
            text=""
        )

        self.after(15, self.update_camera)

    # ---------------- TRANSLATION ----------------

    def update_translation(self):

        if not self.current_sign:
            return

        language = self.language.get()

        translated = translations.get(
            self.current_sign,
            {}
        ).get(language, self.current_sign)

        self.translation_label.configure(
            text=translated
        )

    def change_language(self, selected_language):

        self.update_translation()

    # ---------------- SPEECH ----------------

   
    # ---------------- MULTILINGUAL SPEECH ----------------

    def speak_translation(self):

        if not self.current_sign:
            return

        import os
        import tempfile
        from gtts import gTTS
        import pygame

        language_codes = {
            "English": "en",
            "Tamil": "ta",
            "Hindi": "hi",
            "Telugu": "te",
            "Malayalam": "ml",
            "Kannada": "kn"
        }

        selected_language = self.language.get()

        text_to_speak = translations[
            self.current_sign
        ][selected_language]

        language_code = language_codes[selected_language]

        def speak():

            try:
                pygame.mixer.init()

                with tempfile.NamedTemporaryFile(
                    suffix=".mp3",
                    delete=False
                ) as temp_file:
                    audio_path = temp_file.name

                tts = gTTS(
                    text=text_to_speak,
                    lang=language_code
                )

                tts.save(audio_path)

                pygame.mixer.music.load(audio_path)
                pygame.mixer.music.play()

                while pygame.mixer.music.get_busy():
                    pygame.time.wait(100)

                pygame.mixer.music.unload()
                pygame.mixer.quit()

                os.remove(audio_path)

            except Exception as error:
                print("Speech error:", error)

        threading.Thread(
            target=speak,
            daemon=True
        ).start()


    # ---------------- HISTORY ----------------

    def update_history(self):

        if not self.history:
            return

        history_text = "\n".join(
            f"• {sign.upper()}"
            for sign in reversed(self.history)
        )

        self.history_label.configure(
            text=history_text
        )

    # ---------------- CLOSE ----------------

    def close_app(self):

        self.stop_camera()

        hands.close()

        self.destroy()


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":

    app = ISLTranslator()
    app.mainloop()
