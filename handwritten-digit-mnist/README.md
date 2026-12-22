# Handwritten Digit Classification (MNIST) with a Keras Neural Network

A beginner-friendly deep learning project that trains a small neural network to recognise handwritten digits (0–9) from the MNIST dataset. The model reaches about **97.8% accuracy** on the 10,000 unseen test images after 10 epochs of training, using only one hidden layer.

---

## Table of contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [How the project works](#how-the-project-works)
- [Model architecture](#model-architecture)
- [Training](#training)
- [Results](#results)
- [Diagnosing overfitting](#diagnosing-overfitting)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Possible improvements](#possible-improvements)
- [Technologies](#technologies)

---

## Project overview

Each MNIST image is a 28 × 28 grayscale picture of a handwritten digit. The goal is to predict which digit (0–9) each image shows.

```mermaid
flowchart LR
    A[Handwritten digit<br/>28 × 28 image] --> B[Normalise pixels<br/>0–255 → 0–1]
    B --> C[Flatten<br/>784 values]
    C --> D[Dense 128<br/>ReLU]
    D --> E[Dense 10<br/>softmax]
    E --> F[Predicted digit<br/>0–9]
```

---

## Dataset

The project uses the **MNIST** dataset, loaded directly with `keras.datasets.mnist.load_data()`. It is downloaded automatically the first time you run the notebook.

| Split | Images | Shape per image | Used for |
|-------|--------|-----------------|----------|
| Training | 60,000 | 28 × 28 pixels | Training the model (80% train / 20% validation during `fit`) |
| Test | 10,000 | 28 × 28 pixels | Final evaluation on unseen data |

Pixel values range from 0 (black) to 255 (white). They are divided by 255 so every value falls between 0 and 1, which helps training converge faster.

---

## How the project works

```mermaid
flowchart TD
    subgraph Data
        L[Load MNIST] --> N[Normalise to 0–1]
    end
    subgraph Model
        F[Flatten 28×28 → 784] --> H[Dense 128 · ReLU]
        H --> O[Dense 10 · softmax]
    end
    subgraph Training
        T[Compile<br/>Adam + sparse categorical crossentropy] --> FIT[Fit 10 epochs<br/>20% validation split]
    end
    subgraph Evaluation
        P[Predict on test set] --> AR[argmax → digit]
        AR --> ACC[Accuracy 97.8%]
    end
    N --> F
    O --> T
    FIT --> P
```

**Step by step:**

1. **Load** the 60,000 training and 10,000 test images.
2. **Normalise** pixel values to the range 0–1.
3. **Build** a `Sequential` model: flatten the image, one hidden layer with 128 ReLU neurons, and a 10-neuron softmax output.
4. **Compile** with Adam as the optimiser and `sparse_categorical_crossentropy` as the loss.
5. **Train** for 10 epochs, holding out 20% of the training data for validation.
6. **Evaluate** on the test set and convert the 10 output probabilities into a single predicted digit with `argmax`.

---

## Model architecture

```mermaid
flowchart LR
    I["Input<br/>28 × 28"] --> FL["Flatten<br/>784 values<br/>0 params"]
    FL --> D1["Dense 128<br/>ReLU<br/>100,480 params"]
    D1 --> D2["Dense 10<br/>softmax<br/>1,290 params"]
    D2 --> OUT["Digit 0–9<br/>probabilities"]
```

| Layer | Output shape | Parameters | Purpose |
|-------|--------------|-----------:|---------|
| `Flatten` | (784,) | 0 | Turns the 2D image into a 1D vector |
| `Dense(128, relu)` | (128,) | 100,480 | Learns combinations of pixels (strokes, curves) |
| `Dense(10, softmax)` | (10,) | 1,290 | Converts the features into probabilities for each digit |
| **Total** | | **101,770** | All trainable |

Each `Dense` layer computes `output = activation(W · input + b)`. ReLU sets negative values to zero, and softmax makes the 10 outputs add up to 1.

---

## Training

| Setting | Value |
|---------|-------|
| Optimiser | Adam (default learning rate) |
| Loss | `sparse_categorical_crossentropy` |
| Metric | Accuracy |
| Epochs | 10 |
| Validation split | 20% of training data |
| Batch size | 32 (Keras default, 1,500 steps per epoch) |

---

## Results

### Training history

| Epoch | Train accuracy | Val accuracy | Train loss | Val loss |
|------:|---------------:|-------------:|-----------:|---------:|
| 1 | 0.9162 | 0.9568 | 0.2924 | 0.1557 |
| 2 | 0.9611 | 0.9621 | 0.1315 | 0.1311 |
| 3 | 0.9730 | 0.9688 | 0.0906 | 0.1070 |
| 4 | 0.9790 | 0.9722 | 0.0689 | 0.0934 |
| 5 | 0.9839 | 0.9722 | 0.0530 | 0.0924 |
| 6 | 0.9876 | 0.9733 | 0.0407 | 0.0955 |
| 7 | 0.9911 | 0.9747 | 0.0314 | 0.0915 |
| 8 | 0.9923 | 0.9743 | 0.0265 | 0.0946 |
| 9 | 0.9935 | 0.9752 | 0.0217 | 0.0942 |
| 10 | 0.9953 | 0.9772 | 0.0165 | 0.0934 |

### Test set performance

| Metric | Value |
|--------|------:|
| Test accuracy | **97.81%** |

```mermaid
xychart-beta
    title "Accuracy per epoch"
    x-axis [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y-axis "Accuracy" 0.90 --> 1.00
    line [0.9162, 0.9611, 0.9730, 0.9790, 0.9839, 0.9876, 0.9911, 0.9923, 0.9935, 0.9953]
    line [0.9568, 0.9621, 0.9688, 0.9722, 0.9722, 0.9733, 0.9747, 0.9743, 0.9752, 0.9772]
```

The first line is training accuracy and the second is validation accuracy.

---

## Diagnosing overfitting

Training accuracy keeps climbing toward 99.5%, while validation loss levels off after about epoch 4–5 and validation accuracy rises only slowly. The gap between the two curves is a sign of **mild overfitting**: the model is starting to memorise the training images rather than learn general patterns.

Ways to reduce it:

- **Early stopping** with `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)`.
- **Dropout** after the hidden layer, e.g. `Dropout(0.2)`.
- **More data or augmentation** (small shifts, rotations).
- **Fewer or smaller layers**, if the model is too large for the task.

---

## Getting started

### Requirements

- Python 3.9+
- TensorFlow 2.x (includes Keras)
- matplotlib
- scikit-learn

### Installation

```bash
git clone https://github.com/<your-username>/handwritten-digit-mnist.git
cd handwritten-digit-mnist
pip install tensorflow matplotlib scikit-learn jupyter
```

### Run the notebook

```bash
jupyter notebook HandWritten_Digit_Classification_MNIST.ipynb
```

Run the cells from top to bottom. The MNIST data downloads automatically on the first run (about 11 MB).

---

## Project structure

```
handwritten-digit-mnist/
├── HandWritten_Digit_Classification_MNIST.ipynb   # Main notebook: load, train, evaluate
└── README.md                                      # Project documentation
```

---

## Possible improvements

- Plot training and validation accuracy with a legend for clearer comparison.
- Add a confusion matrix to see which digits are most often confused (for example, 4 and 9).
- Try a Convolutional Neural Network (CNN), which usually reaches above 99% on MNIST.
- Save the trained model with `model.save('digit_model.keras')`.
- Build a small app that lets you draw a digit and see the prediction.

---

## Technologies

- [TensorFlow / Keras](https://www.tensorflow.org/) for building and training the neural network
- [NumPy](https://numpy.org/) for array handling (used implicitly by Keras)
- [Matplotlib](https://matplotlib.org/) for visualising images and training curves
- [scikit-learn](https://scikit-learn.org/) for `accuracy_score`
- [Jupyter Notebook](https://jupyter.org/) as the development environment

---
