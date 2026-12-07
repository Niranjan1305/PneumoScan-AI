import torch
import torch.nn as nn
import timm


class CustomSmallCNN(nn.Module):
  """Lightweight 4-block Convolutional Neural Network (~422k parameters).

  Blocks: Conv2d -> BatchNorm -> ReLU -> MaxPool2d
  Followed by AdaptiveAvgPool2d and an MLP classification head.
  """

  def __init__(self, num_classes=2, in_channels=3):
    super().__init__()
    self.features = nn.Sequential(
        # Block 1
        nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),  # 112x112
        # Block 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),  # 56x56
        # Block 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28
        # Block 4
        nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),  # 1x1
    )
    self.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )

  def forward(self, x):
    feat = self.features(x)
    feat = torch.flatten(feat, 1)
    out = self.classifier(feat)
    return out


def create_model(
    model_name: str, pretrained: bool = True, num_classes: int = 2
):
  """Factory function to instantiate models:

  - 'custom_cnn': CustomSmallCNN
  - 'densenet121', 'efficientnet_b0', 'resnet50', etc.: timm
  """
  name_lower = model_name.lower().replace("-", "_")
  if name_lower in ["custom_cnn", "custom_small_cnn", "customcnn"]:
    return CustomSmallCNN(num_classes=num_classes)
  return timm.create_model(
      model_name, pretrained=pretrained, num_classes=num_classes
  )


def count_parameters(model: nn.Module) -> int:
  """Returns total number of parameters."""
  return sum(p.numel() for p in model.parameters())
