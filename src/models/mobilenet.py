import torch
from torch import nn
from torchvision import models
import os

def create_mobilenet_v2(num_classes, dropout=0.3, pretrained_path=None, device='cpu'):
    """
    Creates a MobileNetV2 architecture with enhanced regularization.
    """
    # MobileNetV2 without pretrained weights initially (to prevent downloading if local weights exist)
    model = models.mobilenet_v2(weights=None)
    
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    else:
        # Fallback to downloading if no local path provided/found
        print("Loading standard pretrained weights from torchvision...")
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    
    # Enhanced classifier with dropout
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.last_channel, num_classes)
    )
    return model
