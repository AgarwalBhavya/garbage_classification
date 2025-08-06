import torch
from torchvision import models

# Load model
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 6)  # update class count
model.load_state_dict(torch.load("garbage_classifier.pth"))
model.eval()

# Dummy input
dummy_input = torch.randn(1, 3, 224, 224)

# Convert
traced_script_module = torch.jit.trace(model, dummy_input)
traced_script_module.save("garbage_classifier_script.pt")

print("TorchScript model saved as garbage_classifier_script.pt")
