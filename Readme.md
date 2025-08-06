### Garbage Classification Using CNN

This project is a Convolutional Neural Network (CNN)-based image classification model to identify types of garbage (e.g., plastic, paper, glass, etc.) using a custom dataset. The goal is to automate waste segregation using AI.

---
### Dataset link
https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification/data

### Project Structure

garbage_classification/
│
├── dataset.py
├── split_dataset.py
├── train.py
├── evaluate.py
├── export_model.py
├── simulate.py
│
├── data_split/       # train/val split
│── simulation_results.csv
│── confusion_matrix.png
│
├── garbage_classifier.pth
├── garbage_classifier_script.pt
│
└── README.md         # project explanation, instructions


---

## 🔧 Setup Instructions

### 1. Clone Repository

```bash
git clone https://github.com/AgarwalBhavya/garbage_classification.git
cd garbage_classification

### 2. Setup Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate  # For Windows

3. Install Dependencies
```bash
pip install -r requirements.txt

Dataset
Place your image dataset inside the data/ folder with the following structure:
garbage_classification/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/

### Split Dataset
Run the dataset splitting script:
```bash
python split_dataset.py

### Train the Model
python train_model.py

### Model Architecture
The CNN model consists of:
1. 3 Convolutional layers
2. MaxPooling and Dropout layers
3. Flatten + Fully Connected layers
4. Softmax output for classification

### Sample Output
Epoch 1/10
Train Loss: 1.34, Accuracy: 65.3%
Validation Loss: 1.12, Accuracy: 70.4%
...
Training complete.
Model saved to trained_model.pth

### Notes
1. Ensure dataset folders only contain image files.
2. Use .gitignore to ignore .idea/, __pycache__/, and .venv/

### Acknowledgments
This project was developed for educational purposes to demonstrate the application of deep learning in waste classification using images.

### Contact
Author: Bhavya Agarwal
LinkedIn: [http://www.linkedin.com/in/bhavya-agarwal-5ba858275]
Email: [agarwal.bhavya2204@gmail.com]

