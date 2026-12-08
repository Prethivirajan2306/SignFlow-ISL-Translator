
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from dynamic_model import DynamicSignLSTM

# ---------------- CONFIGURATION ----------------

DATASET_DIR = "dataset_dynamic/processed"
MODEL_DIR = "models/dynamic"

SEQUENCE_LENGTH = 30
FEATURES = 63
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 8

CLASSES = {
    "good_morning": 0,
    "no_sign": 1
}

DEVICE = torch.device("cpu")

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------- DATASET LOADING ----------------

class DynamicDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def load_dataset():

    sequences = []
    labels = []

    for class_name, label in CLASSES.items():

        folder = os.path.join(DATASET_DIR, class_name)

        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Missing dataset folder: {folder}"
            )

        files = sorted([
            f for f in os.listdir(folder)
            if f.endswith(".npy")
        ])

        print(f"{class_name}: {len(files)} samples")

        for filename in files:

            path = os.path.join(folder, filename)
            data = np.load(path)

            if data.shape != (SEQUENCE_LENGTH, FEATURES):
                print("Skipping invalid:", filename)
                continue

            if not np.isfinite(data).all():
                print("Skipping invalid values:", filename)
                continue

            sequences.append(data)
            labels.append(label)

    if not sequences:
        raise ValueError("No valid sequences found.")

    X = np.array(sequences, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    return X, y


# ---------------- TRAINING ----------------

def train():

    print("\nLoading dynamic dataset...")

    X, y = load_dataset()

    print("Total samples:", len(X))
    print("Dataset shape:", X.shape)

    unique, counts = np.unique(y, return_counts=True)

    if len(unique) != 2:
        raise ValueError(
            "Training requires both GOOD MORNING and NO SIGN samples."
        )

    if min(counts) < 2:
        raise ValueError(
            "At least two samples per class are required for splitting."
        )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_dataset = DynamicDataset(X_train, y_train)
    val_dataset = DynamicDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE
    )

    model = DynamicSignLSTM(
        input_size=FEATURES,
        hidden_size=64,
        num_classes=2
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    patience_counter = 0

    model_path = os.path.join(
        MODEL_DIR,
        "good_morning_lstm.pt"
    )

    print("\nStarting training...")

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == targets).sum().item()
            total += targets.size(0)

        train_loss /= max(len(train_loader), 1)
        train_accuracy = correct / max(total, 1)

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for inputs, targets in val_loader:

                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)

                outputs = model(inputs)

                loss = criterion(outputs, targets)

                val_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == targets
                ).sum().item()

                val_total += targets.size(0)

        val_loss /= max(len(val_loader), 1)
        val_accuracy = val_correct / max(val_total, 1)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2%} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2%}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": CLASSES,
                "input_size": FEATURES,
                "sequence_length": SEQUENCE_LENGTH
            }, model_path)

            print("Best model saved!")

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    print("\nTraining preparation completed.")
    print("Best model path:", model_path)


if __name__ == "__main__":

    train()
