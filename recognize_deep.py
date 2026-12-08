
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import joblib
from collections import deque

# ==========================================
# 1. MODEL SETUP
# ==========================================

DEVICE = torch.device("cpu")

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

print("PyTorch model loaded successfully")
print("Classes:", classes)


# ==========================================
# 2. MEDIAPIPE SETUP
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ==========================================
# 3. WEBCAM SETUP
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam could not be opened")
    hands.close()
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("ISL Recognition Started")
print("Press Q to exit")


# ==========================================
# 4. RECOGNITION HISTORY
# ==========================================

prediction_history = deque(maxlen=7)

# Print probabilities every 15 frames
frame_count = 0


# ==========================================
# 5. MAIN WEBCAM LOOP
# ==========================================

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame")
            break

        frame = cv2.flip(frame, 1)

        # Brightness improvement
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

        prediction_text = "SHOW YOUR HAND"
        confidence_text = ""

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            landmarks = hand.landmark

            # Extract 63 features
            features = np.array(
                [p.x for p in landmarks] +
                [p.y for p in landmarks] +
                [p.z for p in landmarks],
                dtype=np.float32
            ).reshape(1, -1)

            # Apply training scaler
            scaled = scaler.transform(features)

            # PyTorch prediction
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

            confidence = confidence.item()

            predicted_label = classes[
                predicted.item()
            ]

            prediction_history.append(predicted_label)

            # Display raw prediction
            prediction_text = predicted_label.upper()

            confidence_text = (
                f"Confidence: {confidence * 100:.2f}%"
            )

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Print probabilities periodically
            frame_count += 1

            if frame_count % 15 == 0:

                scores = probabilities[0].cpu().numpy()

                print("\n--- GESTURE PROBABILITIES ---")

                for name, score in zip(classes, scores):

                    print(
                        f"{name:10s}: {score * 100:.2f}%"
                    )

                print("Predicted:", predicted_label)
                print("-----------------------------")

        else:

            prediction_history.clear()

        # ==================================
        # 6. DISPLAY RESULTS
        # ==================================

        cv2.rectangle(
            frame,
            (10, 10),
            (600, 115),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            prediction_text,
            (25, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            confidence_text,
            (25, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "ISL Deep Learning Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("ISL Recognition Stopped")
