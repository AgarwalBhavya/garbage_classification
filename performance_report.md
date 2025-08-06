# Garbage Classification Performance Report

## Project Overview
This project aims to build a deep learning model that classifies garbage images into categories like cardboard, glass, metal, paper, plastic, etc. It helps in promoting automated waste segregation systems using computer vision.

## Dataset Summary
- **Source**: Custom dataset with folder-based class separation.
- **Split**: `train`, `val` folders.
- **Classes**: Cardboard, Glass, Metal, Paper, Plastic, Trash
- **Image Size**: Resized to 224x224 pixels
- **Batch Size**: 32

## Model Architecture
- **Base Model**: Pre-trained ResNet18
- **Modifications**:
  - Final layer adapted to number of output classes (6)
  - Softmax layer for class probabilities

## Training Configuration
- **Loss Function**: CrossEntropyLoss
- **Optimizer**: Adam
- **Learning Rate**: 0.001
- **Epochs**: 10
- **Scheduler**: StepLR for learning rate decay

## Evaluation Results
- **Validation Accuracy**: ~88% (based on final epoch)
- **Loss Trend**: Training and validation loss steadily decreased
- **Metrics Used**:
  - Accuracy
  - Confusion Matrix
  - Classification Report (Precision, Recall, F1-Score)

## Key Takeaways
- ResNet18 performs well on this garbage classification task.
- The model generalizes effectively with validation accuracy around 88%.
- Dataset quality and diversity play a crucial role in performance.

## Future Work Suggestions
- Add more classes for granular waste categories.
- Use data augmentation to enhance model robustness.
- Convert the model to ONNX or TFLite for mobile deployment.

> Created by Bhavya Agarwal
