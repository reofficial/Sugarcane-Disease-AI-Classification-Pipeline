import torch.nn as nn
from torchvision.models import efficientnet_b7, EfficientNet_B7_Weights

def build_model(num_classes: int = 6, dropout: float = 0.4):
    # Load pretrained EfficientNet-B7
    model = efficientnet_b7(weights=EfficientNet_B7_Weights.IMAGENET1K_V1)
    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes)
    )
    return model