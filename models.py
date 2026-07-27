import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class PerceptualExtractor(nn.Module):
    """
    Industry-standard feature extractor using a pre-trained ResNet18.
    Extracts deep perceptual features to compare images mathematically,
    bypassing the need for custom, time-consuming GAN training.
    """
    def __init__(self):
        super(PerceptualExtractor, self).__init__()
        # Load pre-trained ResNet18
        base_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        
        # We want to extract features, not classify, so we remove the final FC layer
        self.features = nn.Sequential(*list(base_model.children())[:-1])
        
        # Freeze weights for inference speed
        for param in self.parameters():
            param.requires_grad = False
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns a flat feature vector of size [batch_size, 512]
        x = self.features(x)
        return torch.flatten(x, 1)
