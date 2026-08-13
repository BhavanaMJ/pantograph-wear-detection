import torch
from torch import nn
import timm
import os

def create_efficientnet_b3(num_classes, dropout=0.4, pretrained_path=None, device='cpu'):
    """
    Creates EfficientNet-B3 architecture with strong regularization.
    """
    # Create the model using timm
    model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=num_classes, drop_rate=dropout)
    
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"Loading custom local pretrained weights from {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        
    return model
