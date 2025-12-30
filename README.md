# 🌿 Plant Disease Detection Using Artificial Intelligence

**Course:** COMP-6721 Applied Artificial Intelligence  
**Institution:** Concordia University  
**Date:** December 2025

## Team Members
- Irfan Maknojia  
- Safin Mahesania  
- Shoban Bhowmik  

This project presents a lightweight deep learning system for early detection of plant diseases using leaf images. The goal is to support food security by enabling fast and reliable disease identification, especially in regions with limited access to agricultural experts.

---

## 📸 Dataset Examples

Below are examples of some sample training images from the **PlantVillage** dataset used in this project.

![Sample Training Images](../images/Sample_Training_Images.png)

---

## 📖 Project Overview

Crop diseases pose a serious threat to global food security. Manual inspection is subjective, time-consuming, and often inaccurate.  
This AI-based system leverages **Convolutional Neural Networks (CNNs)** to classify plant leaf images into **38 categories** (healthy and diseased leaves across 14 plant species), enabling fast, scalable, and automated early disease detection.

---

## ✨ Features

- Multi-class classification (38 plant disease categories)
- Lightweight **MobileNetV3-Small** architecture suitable for edge and mobile deployment
- Transfer learning with ImageNet pretrained weights
- Strong data augmentation for improved real-world robustness
- Comprehensive evaluation using accuracy, loss, confusion matrix, precision, recall, and F1-score

---

## 🛠 Tech Stack

- **Language:** Python 3.11  
- **Framework:** PyTorch 2.6.0, Torchvision 0.21.0  
- **Libraries:** NumPy, Matplotlib, scikit-learn, Seaborn  
- **Training Hardware:**  
  - Intel i7-13650HX  
  - NVIDIA RTX 4060 Laptop GPU (8GB)  
  - 16GB RAM  

---

## 📊 Dataset

**PlantVillage Dataset (Colored Version)**  
- **Source:** Kaggle – PlantVillage Dataset  
- **Total Images:** 54,305 RGB images  
- **Classes:** 38 (healthy + diseases across 14 plant species)  
- **Data Split:** 80% training / 10% validation / 10% testing  
- **Preprocessing:**  
  - Resize to 224×224  
  - ImageNet normalization  
  - Data augmentation (rotation, flips, brightness adjustment, random crops) applied to training set only

---

## 🧠 Model Architecture

We used **MobileNetV3-Small**, a lightweight and efficient CNN designed for resource-constrained environments. The architecture uses depthwise separable convolutions and squeeze-and-excitation blocks.

Two training strategies were evaluated:
- Training from scratch  
- Transfer learning using ImageNet pretrained weights

---

## ⚙️ Training Details

- **Optimizer:** Adam (learning rate = 0.0001, betas = 0.5, 0.99)  
- **Loss Function:** CrossEntropyLoss with label smoothing (0.1)  
- **Batch Size:** 64  
- **Input Size:** 224×224  
- **Scheduler:** CosineAnnealingLR (transfer learning only)  
- **Epochs:**  
  - 200 (training from scratch)  
  - 100 (transfer learning)  

---

## 📈 Results

Transfer learning significantly outperformed training from scratch.

| Model             | Accuracy   | Loss   | Macro F1 | Training Time |
|-------------------|------------|--------|----------|---------------|
| From Scratch      | 97.96%     | 0.7357 | 0.9730   | ~2h 49m       |
| Transfer Learning | **99.80%** | 0.6775 | **0.9975** | ~1h 23m       |

### Training Curves

1. Scratch Model Training Curve:
![Scratch Model Training Curve](images/Scratch_Model_Training_Curve.png)

2. Transfer Model Training Curve:
![Transfer Learning Training Curve](images/Transfer_Learning_Training_Curve.png)

### Confusion Matrix

Transfer learning shows an almost perfect diagonal, indicating excellent class separation.

1. Scratch Model Confusion Matrix:
![Scratch Model Confusion Matrix](images/Scratch_Confusion_Matrix.png)

2. Transfer Model Confusion Matrix:
![Transfer Learning Confusion Matrix](images/Transfer_Learning_Confusion_Matrix.png)

---

## 🚀 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR-USERNAME/plant-disease-detection.git
   cd plant-disease-detection

2. Install dependencies:
   ```bash
   pip install torch torchvision numpy matplotlib scikit-learn seaborn

3. Download the [PlantVillage (Color) dataset from Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) and extract it to: `data/plantvillage/color`

---

## ⚠️ Limitations

- Dataset images are captured in controlled environments and may underperform on real field images 
- Requires further testing on actual edge and mobile devices 
- Some disease classes suffer from class imbalance

---

## 🔮 Future Improvements

- Fine-tune using real-world field images 
- Integrate Grad-CAM for visual explanations 
- Deploy as a mobile application using ONNX or TensorFlow Lite 
- Apply quantization and pruning for lighter deployment

---

## 🙏 Acknowledgments

- Dataset: PlantVillage (Kaggle)
- Reference: Jasim et al. (2023) – Plant disease detection model for edge computing devices

---

## 📄 License

- This project is licensed under the MIT License.

---

## 🤝 Contributing

- Contributions are welcome. Feel free to open issues or submit pull requests.

---

## 🌱 Happy farming & early disease detection!
