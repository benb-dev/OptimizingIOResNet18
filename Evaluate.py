import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from dataset import XBDFastDataset
from model import get_damage_model
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt


def verify():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Match the transforms used in training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_dataset = XBDFastDataset(root_dir='./data/xBD_Holds_Patches_256', transform=transform)
    _, val_ds = random_split(full_dataset,
                             [int(0.8 * len(full_dataset)), len(full_dataset) - int(0.8 * len(full_dataset))],
                             generator=torch.Generator().manual_seed(42))  # Seed ensures same split

    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=8)

    model = get_damage_model(num_classes=4).to(DEVICE)
    model.load_state_dict(torch.load("damage_model_final.pth"))
    model.eval()

    all_preds = []
    all_labels = []

    print("Running validation inference...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=['No', 'Minor', 'Major', 'Destroyed'],
                yticklabels=['No', 'Minor', 'Major', 'Destroyed'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Final xBD Damage Classification Performance')
    plt.savefig('holds_set_confusion_matrix.png')

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                target_names=['No', 'Minor', 'Major', 'Destroyed']))


if __name__ == "__main__":
    verify()
