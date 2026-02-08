import os
import time
import copy
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.cuda.amp import GradScaler, autocast
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# ===================== HYPERPARAMETER CONFIGURATION =====================

class Config:
    DATASET_DIR = r"E:\IESA\Balanced_Dataset"
    MODEL_SAVE_DIR = r"E:\IESA\models"
    LOG_DIR = "./logs"
    
    NUM_CLASSES = 9
    IMAGE_SIZE = 224
    BATCH_SIZE = 64  # Increased for hardware efficiency
    EPOCHS = 50      # Longer horizon for convergence analysis
    BASE_LR = 1e-3
    WEIGHT_DECAY = 5e-4
    MIXED_PRECISION = True
    SEED = 42

os.makedirs(Config.MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(Config.LOG_DIR, exist_ok=True)

# Set seed for reproducibility
torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)

# ===================== ADVANCED DATA AUGMENTATION =====================

# Research note: Using AutoAugment or RandAugment often yields better 
# generalization in defect detection compared to manual jitter.
train_transform = transforms.Compose([
    transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
    transforms.RandAugment(num_ops=2, magnitude=9), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ===================== CORE MODEL CLASS =====================

class DefectClassifier(nn.Module):
    """
    Research implementation of MobileNetV3-Small with 
    customized head for industrial defect classification.
    """
    def __init__(self, num_classes, pretrained=True):
        super(DefectClassifier, self).__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v3_small(weights=weights)
        
        # Accessing the feature extractor dimension
        in_features = self.backbone.classifier[0].in_features
        
        # Redefining the classifier with Dropout for regularization
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.Hardswish(),
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

# ===================== TRAINER ENGINE =====================

class ResearchTrainer:
    def __init__(self, model, train_loader, val_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss with Label Smoothing to prevent over-confidence
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer: AdamW is preferred for modern vision transformers/CNNs
        self.optimizer = optim.AdamW(model.parameters(), lr=Config.BASE_LR, weight_decay=Config.WEIGHT_DECAY)
        
        # Scheduler: OneCycleLR for faster convergence and super-convergence behavior
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=Config.BASE_LR, 
            steps_per_epoch=len(train_loader), epochs=Config.EPOCHS
        )
        
        self.scaler = GradScaler(enabled=Config.MIXED_PRECISION)
        self.history = {'train_loss': [], 'val_acc': []}

    def train_epoch(self):
        self.model.train()
        total_loss, correct = 0, 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Automatic Mixed Precision
            with autocast(enabled=Config.MIXED_PRECISION):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            
        return total_loss / len(self.train_loader), correct / len(self.train_loader.dataset)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        total_loss, correct = 0, 0
        all_preds, all_labels = [], []
        
        for inputs, labels in self.val_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            correct += predicted.eq(labels).sum().item()
            
        return correct / len(self.val_loader.dataset), all_labels, all_preds

# ===================== EXECUTION & EXPORT =====================

# Initialize Data
train_ds = datasets.ImageFolder(os.path.join(Config.DATASET_DIR, "train"), train_transform)
val_ds = datasets.ImageFolder(os.path.join(Config.DATASET_DIR, "val"), val_transform)

train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4)

# Initialize Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DefectClassifier(Config.NUM_CLASSES).to(device)
trainer = ResearchTrainer(model, train_loader, val_loader, device)

best_acc = 0.0
for epoch in range(Config.EPOCHS):
    train_loss, train_acc = trainer.train_epoch()
    val_acc, labels, preds = trainer.evaluate()
    
    print(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Val Acc: {val_acc:.2%}")
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), os.path.join(Config.MODEL_SAVE_DIR, "best_model.pth"))
        print(f">> Metric Improvement. State saved.")

# Final Metrics
print("\nFinal Research Report:")
print(classification_report(labels, preds, target_names=train_ds.classes))

# ONNX Export with Metadata
dummy_input = torch.randn(1, 3, Config.IMAGE_SIZE, Config.IMAGE_SIZE).to(device)
onnx_path = os.path.join(Config.MODEL_SAVE_DIR, "defect_model_v1.onnx")
torch.onnx.export(model, dummy_input, onnx_path, opset_version=13, 
                  input_names=['input'], output_names=['output'],
                  dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})