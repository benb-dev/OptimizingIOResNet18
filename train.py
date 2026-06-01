import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from dataset import XBDFastDataset
from model import get_damage_model


def train():
    # Hyperparameters & Device
    BATCH_SIZE = 256
    LR = 0.0001
    EPOCHS = 10
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = torch.amp.GradScaler('cuda')

    # ResNet-18 is optimized for 224x224
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load pre-extracted patch dataset
    # UPDATE THIS PATH to wherever you ran Preprocessing.py
    full_dataset = XBDFastDataset(root_dir='./data/xBD_Patches_256', transform=transform)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=12,
        pin_memory=True,
        persistent_workers=True
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=8)

    model = get_damage_model(num_classes=4, pretrained=True).to(DEVICE)

    # Class weights address the dataset's heavy "no-damage" imbalance
    weights = torch.tensor([1.0, 2.8, 2.9, 3.0]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = 100. * correct / total
        print(f"Loss: {running_loss / len(train_loader):.4f} | Acc: {train_acc:.2f}%")

    torch.save(model.state_dict(), "damage_model_final.pth")
    print("\nTraining Complete. Model saved to damage_model_final.pth")


if __name__ == "__main__":
    train()
