# %%
# IMPORTS

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score
import random

print("All Libraries Imported")
# %%
# CONFIGURATION
DATA_DIR = "dataset/plantvillage/color"

BATCH_SIZE = 64
LR = 0.0001
BETAS = (0.5, 0.99)
IMG_SIZE = 224

EPOCHS_SCRATCH = 200
EPOCHS_TL = 100
# %%
# TRANSFORMS

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2),
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
# %%
# LOADING DATA & SPLIT

full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
num_classes = len(full_dataset.classes)
class_names = full_dataset.classes
total_len = len(full_dataset)

train_len = int(0.8 * total_len)
val_len = int(0.1 * total_len)
test_len = total_len - train_len - val_len

train_ds, val_ds, test_ds = random_split(full_dataset, [train_len, val_len, test_len])

val_ds.dataset.transform = val_test_transform
test_ds.dataset.transform = val_test_transform

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Classes ({num_classes}): {class_names}")
print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
# %%
def imshow(img, title=None):
    img = img.cpu().numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    plt.imshow(img)
    if title:
        plt.title(title, fontsize=10)
    plt.axis('off')

def plot_training(history, title):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12,5))

    # Loss
    plt.subplot(1,2,1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{title}: Loss")
    plt.legend()

    # Accuracy
    plt.subplot(1,2,2)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{title}: Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.show()

# %%
# DISPLAYING RANDOM SAMPLES

images, labels = next(iter(train_loader))
plt.figure(figsize=(15, 8))
for i in range(10):
    idx = random.randint(0, len(images) - 1)
    plt.subplot(2, 5, i + 1)
    imshow(images[idx], title=class_names[labels[idx]])
plt.suptitle("Sample Training Images with Augmentation", fontsize=16)
plt.tight_layout()
plt.show()
# %%
# TRAINING & VALIDATE FUNCTION

def train_model(model, optimizer, criterion, scheduler, epochs):
    device = next(model.parameters()).device

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        train_acc = 100. * correct / total
        train_loss = running_loss / len(train_loader)

        # VAL
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100. * val_correct / val_total
        val_loss /= len(val_loader)

        if scheduler:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch + 1}/{epochs} "
              f"| Train Acc: {train_acc:.2f}% Loss: {train_loss:.4f} "
              f"| Val Acc: {val_acc:.2f}% Loss: {val_loss:.4f}")

    return history
# %%
def evaluate_model(model, criterion, loader=test_loader):
    model.eval()

    all_preds = []
    all_labels = []
    all_losses = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            all_losses.append(loss.item())

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=full_dataset.classes, digits=4)

    accuracy = accuracy_score(all_labels, all_preds) * 100
    avg_loss = np.mean(all_losses)

    return accuracy, avg_loss, cm, report


def plot_confusion_matrix(cm, classes, title):
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes,
                yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.show()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# %%
# TRAINING FROM SCRATCH

model_scratch = models.mobilenet_v3_small(weights=None)
model_scratch.classifier[3] = nn.Linear(model_scratch.classifier[3].in_features, num_classes)
model_scratch = model_scratch.to(device)

# criterion = nn.CrossEntropyLoss()
criterion_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer_scratch = optim.Adam(model_scratch.parameters(), lr=LR, betas=BETAS)

print("\n================ TRAINING SCRATCH MODEL ================\n")
history_scratch = train_model(
    model_scratch,
    optimizer_scratch,
    criterion_smooth,
    scheduler=None,
    epochs=EPOCHS_SCRATCH
)


print("\nEvaluating Scratch Model on Test Set...\n")

acc_s, loss_s, cm_s, report_s = evaluate_model(model_scratch, criterion_smooth)

print(f"Scratch Model Test Accuracy: {acc_s:.2f}%")
print(f"Scratch Model Test Loss: {loss_s:.4f}")
print("\nScratch Model Classification Report:\n")
print(report_s)

plot_confusion_matrix(cm_s, full_dataset.classes, "Scratch Model Confusion Matrix")

plot_training(history_scratch, "Scratch Model Training Progress")
# %%
# TRAINING USING TRANSFER LEARNING

model_tl = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
model_tl.classifier[3] = nn.Linear(model_tl.classifier[3].in_features, num_classes)
model_tl = model_tl.to(device)

criterion_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer_tl = optim.Adam(model_tl.parameters(), lr=LR, betas=BETAS)
scheduler_tl = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_tl, T_max=50, eta_min=1e-6)

print("\n================ TRAINING TRANSFER LEARNING MODEL ================\n")
history_tl = train_model(
    model_tl,
    optimizer_tl,
    criterion_smooth,
    scheduler_tl,
    epochs=EPOCHS_TL
)

print("\nEvaluating Transfer Learning Model on Test Set...\n")

acc_t, loss_t, cm_t, report_t = evaluate_model(model_tl, criterion_smooth)

print(f"Transfer Learning Test Accuracy: {acc_t:.2f}%")
print(f"Transfer Learning Test Loss: {loss_t:.4f}")
print("\nTransfer Learning Classification Report:\n")
print(report_t)

plot_confusion_matrix(cm_t, full_dataset.classes, "Transfer Learning Confusion Matrix")

plot_training(history_tl, "Transfer Learning Training Progress")
# %%
# COMPARISON

print("\n==================== MODEL COMPARISON ====================\n")

acc_s, loss_s, cm_s, report_s = evaluate_model(model_scratch, criterion_smooth)
acc_t, loss_t, cm_t, report_t = evaluate_model(model_tl, criterion_smooth)

# Extracting F1 from classification report
def extract_macro_f1(report):
    for line in report.splitlines():
        if "macro avg" in line:
            return float(line.split()[-2])
    return None

f1_s = extract_macro_f1(report_s)
f1_t = extract_macro_f1(report_t)

print(f"Scratch Model:")
print(f"  Accuracy: {acc_s:.2f}%")
print(f"  Loss: {loss_s:.4f}")
print(f"  Macro F1: {f1_s:.4f}\n")

print(f"Transfer Learning Model:")
print(f"  Accuracy: {acc_t:.2f}%")
print(f"  Loss: {loss_t:.4f}")
print(f"  Macro F1: {f1_t:.4f}\n")

# BAR GRAPH COMPARISON

labels = ["Accuracy (%)", "Loss", "Macro F1"]
scratch_scores = [acc_s, loss_s, f1_s]
transfer_scores = [acc_t, loss_t, f1_t]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10,6))
plt.bar(x - width/2, scratch_scores, width, label="Scratch Model")
plt.bar(x + width/2, transfer_scores, width, label="Transfer Learning")

plt.xticks(x, labels)
plt.ylabel("Score")
plt.title("Scratch vs Transfer Learning Performance")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.3)
plt.show()