import os
import tifffile as tiff
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# =========================
# Dataset
# =========================

class HSDataset(Dataset):
    def __init__(self, folder):
        self.paths = []
        self.labels = []

        for file in os.listdir(folder):
            if file.endswith(".tif"):
                path = os.path.join(folder, file)

                label = 0 if "Health" in file else 1

                self.paths.append(path)
                self.labels.append(label)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = tiff.imread(self.paths[idx])

        if img.shape != (32, 32, 125):
            return self.__getitem__((idx + 1) % len(self))

        img = torch.tensor(img, dtype=torch.float32)

        # Normalize
        img = img / 255.0

        # HWC -> CHW
        img = img.permute(2, 0, 1)

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return img, label


# =========================
# Paths
# =========================

base_path = r"C:\Users\qaisg\OneDrive\Desktop\Kaggle_Prepared"

train_folder = os.path.join(base_path, "train", "HS")
val_folder = os.path.join(base_path, "val", "HS")


# =========================
# Load Dataset
# =========================

train_hs = HSDataset(train_folder)
val_hs = HSDataset(val_folder)

train_hs.paths += val_hs.paths
train_hs.labels += val_hs.labels

train_size = int(0.8 * len(train_hs))
val_size = len(train_hs) - train_size

train_dataset, val_dataset = random_split(train_hs, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

print("Total images:", len(train_hs))
print("Train images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# =========================
# Improved CNN Model
# =========================

class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(125, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =========================
# Training Setup
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = ImprovedCNN().to(device)

class_weights = torch.tensor([4.0, 1.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 20
best_f1 = 0
best_accuracy = 0


# =========================
# Training + Validation
# =========================

for epoch in range(epochs):
    model.train()

    total_loss = 0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        outputs = model(imgs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()

    correct = 0
    total = 0

    all_preds = []
    all_labels = []


    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total

    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    print(f"Epoch [{epoch + 1}/{epochs}]")
    print(f"Loss: {total_loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print("-" * 40)

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_accuracy = accuracy
        torch.save(model.state_dict(), "best_cnn_model.pth")
        print("Best model saved.")

# =========================
# Final Evaluation on Best Model
# =========================

print("\nFinal Best Accuracy:", best_accuracy)

# Load best saved model
model.load_state_dict(torch.load("best_cnn_model.pth"))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        outputs = model(imgs)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_preds,
    target_names=["Healthy", "Diseased"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))