
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
DATA_DIR = "dataset"
OUTPUT_DIR = "deep_model"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
X, y = [], []

for gesture in sorted(os.listdir(DATA_DIR)):
    folder = os.path.join(DATA_DIR, gesture)

    if not os.path.isdir(folder):
        continue

    for filename in os.listdir(folder):
        if filename.endswith(".npy"):
            values = np.load(os.path.join(folder, filename))

            if values.shape == (63,) and np.isfinite(values).all():
                X.append(values)
                y.append(gesture)

X = np.array(X, dtype=np.float32)
y = np.array(y)

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

# Convert to tensors
train_dataset = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train, dtype=torch.long)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

# Neural network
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


model = ISLNet(63, len(encoder.classes_)).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

# Training
EPOCHS = 100
best_loss = float("inf")
patience = 12
wait = 0

print("\nStarting PyTorch training...")
print("Classes:", list(encoder.classes_))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for features, labels in train_loader:
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    if average_loss < best_loss:
        best_loss = average_loss
        wait = 0

        torch.save(model.state_dict(),
                   os.path.join(OUTPUT_DIR, "best_model.pt"))
    else:
        wait += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

    if wait >= patience:
        print("Early stopping.")
        break

# Load best training checkpoint
model.load_state_dict(
    torch.load(
        os.path.join(OUTPUT_DIR, "best_model.pt"),
        map_location=DEVICE,
        weights_only=True
    )
)

# Evaluation
model.eval()

with torch.no_grad():
    test_tensor = torch.tensor(X_test).to(DEVICE)
    predictions = model(test_tensor).argmax(dim=1).cpu().numpy()

accuracy = accuracy_score(y_test, predictions)

print("\nTEST RESULTS")
print("-----------------------")
print(f"Test accuracy: {accuracy * 100:.2f}%")

print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
))

# Save model information
torch.save(
    model.state_dict(),
    os.path.join(OUTPUT_DIR, "best_model.pt")
)

joblib.dump(
    scaler,
    os.path.join(OUTPUT_DIR, "scaler.pkl")
)

joblib.dump(
    encoder,
    os.path.join(OUTPUT_DIR, "label_encoder.pkl")
)

print("Model saved in:", OUTPUT_DIR)
print("Training completed!")
