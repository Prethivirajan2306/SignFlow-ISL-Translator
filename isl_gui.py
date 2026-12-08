
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import joblib
import customtkinter as ctk
import threading
import tempfile
import os
import pygame

from PIL import Image
from gtts import gTTS
from collections import deque, Counter

# ==================================================
# CONFIGURATION
# ==================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DEVICE = torch.device("cpu")

BG = "#0B1120"
CARD = "#151F32"
CARD_LIGHT = "#1C2940"
BLUE = "#3B82F6"
PURPLE = "#8B5CF6"
GREEN = "#22C55E"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"

# ==================================================
# LOAD DEEP LEARNING MODEL
# ==================================================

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

# ==================================================
# MEDIAPIPE HAND DETECTION
# ==================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ==================================================
# MULTILINGUAL TRANSLATIONS
# ==================================================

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

LANGUAGE_CODES = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
    "Telugu": "te",
    "Malayalam": "ml",
    "Kannada": "kn"
}

# ==================================================
# MAIN APPLICATION
# ==================================================

class ISLTranslator(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("SignFlow | Indian Sign Language Translator")

        self.geometry("1250x780")
        self.minsize(1050, 680)

        self.configure(fg_color=BG)

        # Camera variables
        self.cap = None
        self.camera_running = False
        self.photo = None

        # Recognition variables
        self.current_sign = ""
        self.confidence = 0

        # Continuous sentence variables
        self.recognized_signs = []
        self.last_added_sign = ""

        self.prediction_history = deque(maxlen=7)

        # Speech variables
        self.speech_lock = threading.Lock()
        self.speech_busy = False

        self.create_interface()

        self.protocol(
            "WM_DELETE_WINDOW",
            self.close_app
        )

    # ==================================================
    # USER INTERFACE
    # ==================================================

    def create_interface(self):

        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)

        self.grid_rowconfigure(1, weight=1)

        # ---------------- HEADER ----------------

        header = ctk.CTkFrame(
            self,
            fg_color=CARD,
            corner_radius=0,
            height=85
        )

        header.grid(
            row=0,
            column=0,
            columnspan=2,
            sticky="ew"
        )

        header.grid_columnconfigure(0, weight=1)

        brand = ctk.CTkFrame(
            header,
            fg_color="transparent"
        )

        brand.grid(
            row=0,
            column=0,
            padx=28,
            pady=15,
            sticky="w"
        )

        ctk.CTkLabel(
            brand,
            text="✋  SIGNFLOW",
            font=("Segoe UI", 27, "bold"),
            text_color=WHITE
        ).pack(anchor="w")

        ctk.CTkLabel(
            brand,
            text="INDIAN SIGN LANGUAGE TRANSLATOR",
            font=("Segoe UI", 10, "bold"),
            text_color=MUTED
        ).pack(anchor="w")

        header_right = ctk.CTkFrame(
            header,
            fg_color="transparent"
        )

        header_right.grid(
            row=0,
            column=1,
            padx=28
        )

        self.status_label = ctk.CTkLabel(
            header_right,
            text="● SYSTEM READY",
            text_color=GREEN,
            font=("Segoe UI", 12, "bold")
        )

        self.status_label.pack()

        # ---------------- LEFT CAMERA PANEL ----------------

        left = ctk.CTkFrame(
            self,
            fg_color=CARD,
            corner_radius=20
        )

        left.grid(
            row=1,
            column=0,
            padx=(20, 10),
            pady=20,
            sticky="nsew"
        )

        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)

        camera_header = ctk.CTkFrame(
            left,
            fg_color="transparent"
        )

        camera_header.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=22,
            pady=(20, 12)
        )

        ctk.CTkLabel(
            camera_header,
            text="LIVE CAMERA",
            font=("Segoe UI", 19, "bold"),
            text_color=WHITE
        ).pack(side="left")

        ctk.CTkLabel(
            camera_header,
            text="● LIVE FEED",
            font=("Segoe UI", 11, "bold"),
            text_color=GREEN
        ).pack(side="right")

        self.camera_label = ctk.CTkLabel(
            left,
            text="CAMERA PREVIEW\n\n"
                 "Position your hand inside the frame\n"
                 "to recognize your sign",
            fg_color="#080E1A",
            text_color=MUTED,
            font=("Segoe UI", 16),
            corner_radius=15
        )

        self.camera_label.grid(
            row=1,
            column=0,
            padx=20,
            pady=5,
            sticky="nsew"
        )

        self.camera_button = ctk.CTkButton(
            left,
            text="▶   START CAMERA",
            height=48,
            corner_radius=12,
            fg_color=BLUE,
            hover_color="#2563EB",
            font=("Segoe UI", 15, "bold"),
            command=self.toggle_camera
        )

        self.camera_button.grid(
            row=2,
            column=0,
            padx=20,
            pady=20,
            sticky="ew"
        )

        # ---------------- RIGHT PANEL ----------------

        right = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        right.grid(
            row=1,
            column=1,
            padx=(10, 20),
            pady=20,
            sticky="nsew"
        )

        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        # ---------------- SIGN RECOGNITION CARD ----------------

        sign_card = ctk.CTkFrame(
            right,
            fg_color=CARD,
            corner_radius=20
        )

        sign_card.grid(
            row=0,
            column=0,
            sticky="ew",
            pady=(0, 15)
        )

        ctk.CTkLabel(
            sign_card,
            text="01  /  SIGN RECOGNITION",
            font=("Segoe UI", 12, "bold"),
            text_color=MUTED
        ).pack(
            anchor="w",
            padx=22,
            pady=(20, 12)
        )

        self.sign_label = ctk.CTkLabel(
            sign_card,
            text="Waiting...",
            font=("Segoe UI", 36, "bold"),
            text_color="#60A5FA"
        )

        self.sign_label.pack(pady=12)

        self.confidence_label = ctk.CTkLabel(
            sign_card,
            text="Confidence  --",
            font=("Segoe UI", 13),
            text_color=MUTED
        )

        self.confidence_label.pack(
            pady=(0, 20)
        )

        # ---------------- TRANSLATION CARD ----------------

        translation_card = ctk.CTkFrame(
            right,
            fg_color=CARD,
            corner_radius=20
        )

        translation_card.grid(
            row=1,
            column=0,
            sticky="nsew"
        )

        translation_card.grid_columnconfigure(0, weight=1)

        translation_card.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(
            translation_card,
            text="02  /  TRANSLATED SENTENCE",
            font=("Segoe UI", 12, "bold"),
            text_color=MUTED
        ).grid(
            row=0,
            column=0,
            padx=22,
            pady=(20, 12),
            sticky="w"
        )

        # Language selection

        ctk.CTkLabel(
            translation_card,
            text="OUTPUT LANGUAGE",
            font=("Segoe UI", 11, "bold"),
            text_color=MUTED
        ).grid(
            row=1,
            column=0,
            padx=22,
            pady=(5, 8),
            sticky="w"
        )

        self.language = ctk.StringVar(
            value="Tamil"
        )

        self.language_menu = ctk.CTkOptionMenu(
            translation_card,
            values=[
                "English",
                "Tamil",
                "Hindi",
                "Telugu",
                "Malayalam",
                "Kannada"
            ],
            variable=self.language,
            height=42,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            button_color=BLUE,
            button_hover_color="#2563EB",
            font=("Segoe UI", 14),
            command=self.change_language
        )

        self.language_menu.grid(
            row=2,
            column=0,
            padx=22,
            sticky="ew"
        )

        # Continuous sentence textbox

        self.translation_label = ctk.CTkTextbox(
            translation_card,
            height=130,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            text_color="#4ADE80",
            font=("Segoe UI", 23, "bold"),
            wrap="word"
        )

        self.translation_label.grid(
            row=3,
            column=0,
            padx=22,
            pady=(20, 10),
            sticky="nsew"
        )

        self.translation_label.insert(
            "1.0",
            "Your translated sentence will appear here..."
        )

        self.translation_label.configure(
            state="disabled"
        )

        self.translation_description = ctk.CTkLabel(
            translation_card,
            text="Waiting for sign recognition",
            font=("Segoe UI", 12),
            text_color=MUTED
        )

        self.translation_description.grid(
            row=4,
            column=0,
            pady=8
        )

        # Speak button

        self.speak_button = ctk.CTkButton(
            translation_card,
            text="🔊     SPEAK SENTENCE",
            height=46,
            corner_radius=12,
            fg_color=PURPLE,
            hover_color="#7C3AED",
            font=("Segoe UI", 14, "bold"),
            command=self.speak_translation
        )

        self.speak_button.grid(
            row=5,
            column=0,
            padx=22,
            pady=(8, 10),
            sticky="ew"
        )

        # Clear button

        self.clear_button = ctk.CTkButton(
            translation_card,
            text="CLEAR SENTENCE",
            height=40,
            corner_radius=10,
            fg_color="#334155",
            hover_color="#475569",
            font=("Segoe UI", 12, "bold"),
            command=self.clear_sentence
        )

        self.clear_button.grid(
            row=6,
            column=0,
            padx=22,
            pady=(0, 18),
            sticky="ew"
        )

        # ---------------- FOOTER ----------------

        footer = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        footer.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=25,
            pady=(0, 12)
        )

        ctk.CTkLabel(
            footer,
            text="AI POWERED  •  MEDIAPIPE  •  PYTORCH",
            font=("Segoe UI", 10, "bold"),
            text_color=MUTED
        ).pack(side="left")

        ctk.CTkLabel(
            footer,
            text="ISL MULTILINGUAL DEMO  |  v2.0",
            font=("Segoe UI", 10, "bold"),
            text_color=MUTED
        ).pack(side="right")

    # ==================================================
    # CAMERA CONTROL
    # ==================================================

    def toggle_camera(self):

        if not self.camera_running:

            self.cap = cv2.VideoCapture(0)

            if not self.cap.isOpened():

                self.status_label.configure(
                    text="● CAMERA ERROR",
                    text_color="#EF4444"
                )

                self.cap.release()
                self.cap = None
                return

            self.cap.set(
                cv2.CAP_PROP_FRAME_WIDTH, 1280
            )

            self.cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT, 720
            )

            self.camera_running = True

            self.camera_button.configure(
                text="■   STOP CAMERA",
                fg_color="#DC2626",
                hover_color="#B91C1C"
            )

            self.status_label.configure(
                text="● CAMERA RUNNING",
                text_color=GREEN
            )

            self.update_camera()

        else:

            self.stop_camera()

    def stop_camera(self):

        self.camera_running = False

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        self.prediction_history.clear()
        self.last_added_sign = ""

        self.camera_button.configure(
            text="▶   START CAMERA",
            fg_color=BLUE,
            hover_color="#2563EB"
        )

        self.camera_label.configure(
            image=None,
            text="CAMERA PREVIEW\n\n"
                 "Position your hand inside the frame\n"
                 "to recognize your sign"
        )

        self.photo = None

        self.status_label.configure(
            text="● CAMERA STOPPED",
            text_color="#F59E0B"
        )

    # ==================================================
    # DEEP LEARNING PREDICTION
    # ==================================================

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

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        return (
            classes[predicted.item()],
            confidence.item()
        )

    # ==================================================
    # CAMERA FRAME UPDATE
    # ==================================================

    def update_camera(self):

        if not self.camera_running:
            return

        success, frame = self.cap.read()

        if not success:

            self.stop_camera()
            return

        frame = cv2.flip(frame, 1)

        frame = cv2.convertScaleAbs(
            frame,
            alpha=1.2,
            beta=35
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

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

                self.prediction_history.append(sign)

                if len(self.prediction_history) >= 5:

                    stable_sign = Counter(
                        self.prediction_history
                    ).most_common(1)[0][0]

                    count = self.prediction_history.count(
                        stable_sign
                    )

                    if count >= 4:

                        self.current_sign = stable_sign
                        self.confidence = confidence

                        self.sign_label.configure(
                            text=stable_sign.upper()
                        )

                        self.confidence_label.configure(
                            text=f"Confidence  {confidence * 100:.1f}%"
                        )

                        # Add a newly recognized sign once

                        if stable_sign != self.last_added_sign:

                            self.recognized_signs.append(
                                stable_sign
                            )

                            self.last_added_sign = stable_sign

                            self.update_translation()

            else:

                self.prediction_history.clear()

                self.sign_label.configure(
                    text="UNCERTAIN"
                )

                self.confidence_label.configure(
                    text=f"Confidence  {confidence * 100:.1f}%"
                )

        else:

            # Hand removed: allow the same sign again

            self.prediction_history.clear()
            self.last_added_sign = ""

            self.sign_label.configure(
                text="SHOW YOUR HAND"
            )

            self.confidence_label.configure(
                text="Confidence  --"
            )

        # Display camera image

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame)

        image.thumbnail((800, 550))

        self.photo = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=image.size
        )

        self.camera_label.configure(
            image=self.photo,
            text=""
        )

        self.after(
            15,
            self.update_camera
        )

    # ==================================================
    # CONTINUOUS SENTENCE TRANSLATION
    # ==================================================

    def update_translation(self):

        language = self.language.get()

        if not self.recognized_signs:

            sentence = "Your translated sentence will appear here..."

        else:

            translated_words = []

            for sign in self.recognized_signs:

                word = translations[sign][language]

                translated_words.append(word)

            sentence = " ".join(
                translated_words
            )

        self.translation_label.configure(
            state="normal"
        )

        self.translation_label.delete(
            "1.0",
            "end"
        )

        self.translation_label.insert(
            "1.0",
            sentence
        )

        self.translation_label.configure(
            state="disabled"
        )

        self.translation_description.configure(
            text=f"Sentence translated into {language}"
        )

    # ==================================================
    # CHANGE LANGUAGE
    # ==================================================

    def change_language(self, selected_language):

        self.update_translation()

    # ==================================================
    # SPEAK COMPLETE SENTENCE
    # ==================================================

    def speak_translation(self):

        if not self.recognized_signs:
            return

        if self.speech_busy:
            return

        selected_language = self.language.get()

        translated_sentence = " ".join(
            translations[sign][selected_language]
            for sign in self.recognized_signs
        )

        language_code = LANGUAGE_CODES[
            selected_language
        ]

        self.speech_busy = True

        self.speak_button.configure(
            text="GENERATING SPEECH...",
            state="disabled"
        )

        def speak():

            audio_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    suffix=".mp3",
                    delete=False
                ) as temp_file:

                    audio_path = temp_file.name

                # Generate audio for the complete sentence

                tts = gTTS(
                    text=translated_sentence,
                    lang=language_code
                )

                tts.save(audio_path)

                with self.speech_lock:

                    pygame.mixer.init()

                    pygame.mixer.music.load(
                        audio_path
                    )

                    pygame.mixer.music.play()

                    while pygame.mixer.music.get_busy():

                        pygame.time.wait(100)

                    pygame.mixer.music.unload()
                    pygame.mixer.quit()

            except Exception as error:

                print("Speech error:", error)

            finally:

                if audio_path and os.path.exists(audio_path):

                    try:
                        os.remove(audio_path)

                    except OSError:
                        pass

                def finish_speech():

                    self.speech_busy = False

                    if self.winfo_exists():

                        self.speak_button.configure(
                            text="🔊     SPEAK SENTENCE",
                            state="normal"
                        )

                self.after(
                    0,
                    finish_speech
                )

        threading.Thread(
            target=speak,
            daemon=True
        ).start()

    # ==================================================
    # CLEAR SENTENCE
    # ==================================================

    def clear_sentence(self):

        self.recognized_signs.clear()

        self.prediction_history.clear()

        self.current_sign = ""
        self.last_added_sign = ""
        self.confidence = 0

        self.sign_label.configure(
            text="Waiting..."
        )

        self.confidence_label.configure(
            text="Confidence  --"
        )

        self.update_translation()

    # ==================================================
    # CLOSE APPLICATION
    # ==================================================

    def close_app(self):

        self.stop_camera()

        hands.close()

        self.destroy()


# ==================================================
# START APPLICATION
# ==================================================

if __name__ == "__main__":

    app = ISLTranslator()

    app.mainloop()
