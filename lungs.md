# Inspect-AI: Unsupervised Lung Anomaly Detection System

Inspect-AI is an unsupervised machine vision application designed to isolate and flag structural anomalies in lung CT slices using a Convolutional Autoencoder. Instead of relying on massive labeled datasets of specific diseases, this system is trained exclusively on healthy tissue distributions. It acts as a "Healthy Structure Filter," identifying anomalies based on pixel-level reconstruction failures.

---

## 🏗️ Core Architecture & Concept

Traditional medical diagnostic models often suffer from extreme data imbalance because normal scans are abundant while pathologically confirmed disease scans are scarce. This project bypasses class-bias entirely via **Unsupervised Outlier Isolation**.

### The Hourglass Pipeline
1. **The Encoder:** Downsamples a $512 \times 512 \times 1$ grayscale input scan through successive Convolutional layers (`Conv2d`) and Max Pooling layers down to a highly compressed spatial map.
2. **The Bottleneck:** Flattens and forces the features through a tight latent space constraint (297 neurons). This restriction blocks the network from blindly memorizing inputs, forcing it to extract generalized structural layouts of healthy lung tissue.
3. **The Decoder:** Takes the latent coordinates and uses Transpose Convolutions (`ConvTranspose2d`) to expand the features back into a $512 \times 512 \times 1$ image space, attempting to reconstruct a perfect, healthy replica of the input scan.

---

## 🚨 How the Model Detects Anomalies

Because the network only learns how to draw healthy anatomical profiles, **it physically cannot reconstruct foreign or anomalous geometries** (such as tumors, nodules, or sharp artificial mask borders). 

When fed an anomalous scan:
* **The Reality (Input):** Contains the underlying structural abnormality or target tissue lesion.
* **The Prediction (Reconstruction):** The autoencoder smooths out the lesion, substituting it with its learned template of healthy, normal tissue.
* **The Isolation (Heatmap):** The backend computes an absolute pixel-by-pixel matrix difference map:
  $$\text{Heatmap} = |\text{Original} - \text{Reconstruction}|$$

Where the tissue matches healthy templates, the error maps to zero (**Deep Blue**). Where the model fails to match reality due to an abnormality, the reconstruction error spikes cleanly (**Bright Red/Orange**), signaling a localized anomaly.

---

## 📂 Project Repository Structure

```text
Lung-Anomaly-App/
├── app.py                            # Interactive Streamlit Web Application
├── convnet_autoencoder_weights.pth   # Pre-trained PyTorch Model Weights (.pth)
├── notebook_pipeline.ipynb          # Google Colab Training & Evaluation Notebook
└── README.md                         # Project Documentation