import torch
import torch.nn as nn
from torchvision import models


def get_damage_model(num_classes=4, pretrained=True):
    # Load ResNet18
    if pretrained:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    else:
        model = models.resnet18()

    # Replace the fully connected (fc) layer
    # in_features will be 512 for ResNet18
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


if __name__ == "__main__":
    # Quick test to verify output shape
    net = get_damage_model()
    test_input = torch.randn(1, 3, 64, 64)
    output = net(test_input)
    print(f"Output shape: {output.shape}")  # Should be [1, 4]