# Metric Learning Image Search

## Overview

This project implements metric learning to train a convolutional neural network that embeds images into a space where visually similar items are positioned close together. The trained model can power image similarity search, recommendation systems, and content-based image retrieval applications.

The model is trained on the CIFAR-100 dataset and learns to group similar object categories (e.g., animals with animals, vehicles with vehicles) through anchor-positive pair training.

## Features

- **Custom Metric Learning Model** — Anchor-positive pair training with contrastive loss
- **Normalized 8-Dimensional Embeddings** — Efficient similarity computation via dot products on a unit sphere
- **CNN Architecture** — Convolutional neural network with global average pooling and dense projection
- **Early Stopping** — Prevents overfitting with configurable patience
- **Comprehensive Evaluation** — Visual nearest-neighbor collages, confusion matrix analysis, cosine similarity ranking

## Architecture

| Layer | Details |
|-------|---------|
| Input | 32x32x3 RGB images |
| Conv2D Blocks | 3 layers (32, 64, 128 filters) with stride=2 |
| Spatial Aggregation | GlobalAveragePooling2D |
| Embedding | Dense(8) + UnitNormalization |
| Output | 8-dimensional normalized embedding vector |

## Dataset

This project uses the **CIFAR-100** dataset (60,000 32x32 color images across 100 classes). The dataset is downloaded automatically by Keras when you run the notebook — no manual download is required.

```python
from keras.datasets import cifar100
(x_train, y_train), (x_test, y_test) = cifar100.load_data()
```

More information: [CIFAR-100 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

## Requirements

- Python 3.7+
- TensorFlow 2.x
- Keras
- NumPy
- Matplotlib
- Pillow (PIL)
- scikit-learn

## Installation

```bash
pip install tensorflow keras numpy matplotlib pillow scikit-learn
```

## Usage

1. Open the Jupyter notebook:
   ```bash
   jupyter notebook metric_learning.ipynb
   ```

2. Run all cells sequentially. The notebook will:
   - Download CIFAR-100 automatically (first run)
   - Preprocess and normalize the data
   - Build and compile the embedding model
   - Train the model with early stopping
   - Generate visualizations and evaluation metrics

## Training Details

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=1e-3) |
| Loss | Sparse Categorical Crossentropy on cosine similarity logits |
| Temperature | 0.2 |
| Epochs | Up to 20 (early stopping, patience=3) |
| Batches/Epoch | 1,000 |

## Results

The trained model demonstrates:
- **Semantic grouping** — animals cluster with animals, vehicles with vehicles
- **Nearest-neighbor retrieval** — query images return visually similar results
- **Trade-offs** — some difficulty distinguishing highly similar sub-categories (e.g., different dog breeds)

## Applications

- Image search ("find similar images")
- Product recommendations in e-commerce
- Content moderation and duplicate detection
- Customer segmentation via visual embeddings

## References

- [Keras Metric Learning Example](https://keras.io/examples/vision/metric_learning/)
- [CIFAR-100 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

## Author

Ben Laufer — GSB 545, Cal Poly SLO
