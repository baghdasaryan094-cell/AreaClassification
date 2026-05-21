# =========================================
# INSTALL
# =========================================
!pip install pytorch-lightning kagglehub, torch, matplotlib, numpy

# =========================================
# IMPORTS
# =========================================
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import kagglehub

# =========================================
# DOWNLOAD DATASET
# =========================================
path = kagglehub.dataset_download("puneet6060/intel-image-classification")

print("Dataset path:", path)
print("Folders:", os.listdir(path))

train_path = os.path.join(path, "seg_train/seg_train")
test_path  = os.path.join(path, "seg_test/seg_test")

# =========================================
# TRANSFORMS
# =========================================
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )
])

# =========================================
# DATASETS
# =========================================
train_dataset = datasets.ImageFolder(train_path, transform=transform)
test_dataset  = datasets.ImageFolder(test_path,  transform=transform)

print("Classes:", train_dataset.classes)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False, num_workers=2)

# =========================================
# LIGHTNING MODEL
# =========================================
class LightningCNN(pl.LightningModule):

    def __init__(self):
        super().__init__()

        self.train_losses  = []
        self.val_accuracies = []

        self.epoch_losses   = []
        self.val_correct    = 0
        self.val_total      = 0

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 75x75
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 37x37
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2) # 18x18
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 6)
        )

        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x))

    # ── Train ──────────────────────────────
    def training_step(self, batch, batch_idx):
        images, labels = batch
        loss = self.criterion(self(images), labels)
        self.epoch_losses.append(loss.item())
        return loss

    def on_train_epoch_end(self):
        avg_loss = sum(self.epoch_losses) / len(self.epoch_losses)
        self.train_losses.append(avg_loss)
        self.epoch_losses = []
        print(f"Train Loss: {avg_loss:.4f}")

    # ── Validation (յուրաքանչյուր epoch-ից հետո) ──
    def validation_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        _, predicted = torch.max(outputs, 1)
        self.val_correct += (predicted == labels).sum().item()
        self.val_total   += labels.size(0)

    def on_validation_epoch_end(self):
        if self.val_total == 0:
            return
        accuracy = self.val_correct / self.val_total
        self.val_accuracies.append(accuracy)
        print(f"Val Accuracy: {accuracy:.4f}")
        self.val_correct = 0
        self.val_total   = 0

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=0.001)

# =========================================
# TRAINER
# =========================================
model = LightningCNN()

trainer = pl.Trainer(
    max_epochs=10,
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=1
)

trainer.fit(model, train_loader, test_loader)  # test_loader-ը validation-ի համար

# =========================================
# PLOTS
# =========================================
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(model.train_losses)
plt.title("Training Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(model.val_accuracies)
plt.title("Validation Accuracy per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.show()