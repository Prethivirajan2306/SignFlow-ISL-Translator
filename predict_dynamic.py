
import os
import sys
import numpy as np
import torch

from dynamic_model import DynamicSignLSTM

# ---------------- CONFIGURATION ----------------

MODEL_PATH = "models/dynamic/good_morning_lstm.pt"

DEVICE = torch.device("cpu")

CLASSES = {
    0: "GOOD MORNING",
    1: "NO SIGN"
}


# ---------------- LOAD MODEL ----------------

def load_model():

    if not os.path.exists(MODEL_PATH):
        print("Model checkpoint not found.")
        print("Training is not possible yet because NO SIGN samples are missing.")
        return None

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model = DynamicSignLSTM(
        input_size=63,
        hidden_size=64,
        num_classes=2
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    print("Dynamic model loaded successfully!")

    return model


# ---------------- PREDICTION ----------------

def predict(model, sequence):

    if sequence.shape != (30, 63):
        raise ValueError(
            f"Expected (30, 63), received {sequence.shape}"
        )

    if not np.isfinite(sequence).all():
        raise ValueError("Sequence contains invalid values.")

    tensor = torch.tensor(
        sequence,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    class_name = CLASSES[prediction.item()]

    return class_name, confidence.item()


# ---------------- TEST EXISTING SEQUENCES ----------------

def test_existing_samples(model):

    folder = "dataset_dynamic/processed/good_morning"

    files = sorted([
        f for f in os.listdir(folder)
        if f.endswith(".npy")
    ])

    if not files:
        print("No test sequences found.")
        return

    print("\n===== DYNAMIC SIGN PREDICTION TEST =====")

    for filename in files:

        path = os.path.join(folder, filename)

        sequence = np.load(path)

        try:

            prediction, confidence = predict(
                model,
                sequence
            )

            print(
                f"{filename} -> "
                f"{prediction} "
                f"({confidence * 100:.2f}%)"
            )

        except Exception as error:

            print(filename, "ERROR:", error)


# ---------------- MAIN ----------------

if __name__ == "__main__":

    model = load_model()

    if model is None:
        sys.exit(0)

    test_existing_samples(model)
