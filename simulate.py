import torch
from torchvision import transforms
from PIL import Image
import os
import time
import csv
from torchvision import models

# Load model
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 6)  # change class count
model.load_state_dict(torch.load("garbage_classifier.pth"))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
input_dir = "cardboard"
output_csv = "simulation_results.csv"

# Create CSV file
with open(output_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Image', 'Predicted Class', 'Confidence'])

    # Simulate conveyor belt
    for img_name in os.listdir(input_dir):
        img_path = os.path.join(input_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output[0], dim=0)
            confidence, pred_idx = torch.max(probs, 0)
            predicted_class = class_names[pred_idx.item()]

        print(f"{img_name}: {predicted_class} ({confidence.item()*100:.2f}%)")

        writer.writerow([img_name, predicted_class, confidence.item()])

        # Sleep to simulate delay
        time.sleep(1)
