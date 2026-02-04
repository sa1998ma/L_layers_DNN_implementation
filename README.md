# L-layer DNN Implementation (From Scratch)

This project is an implementation of a fully-connected **Deep Neural Network (DNN)** with multiple layers, built **from scratch using NumPy**, as part of a Deep Learning class assignment.

The goal of this project is to understand the internal mechanics of neural networks without relying on high-level deep learning frameworks.

---

## 📁 Project Structure

```
L_layers_DNN_implementation/
│
├── main.py          # Main implementation of the L-layer DNN
├── README.md        # Project documentation
├── .gitignore       # Files and folders ignored by Git
```

> ⚠️ The dataset file (`mnist.npz`) is intentionally **not included** in the repository.

---

## 🧠 Features

- Implementation of an L-layer fully connected neural network  
- Forward propagation  
- Backward propagation  
- Parameter initialization  
- Gradient descent optimization  
- Training and evaluation on the MNIST dataset  

---

## 📊 Dataset

This project uses the **MNIST** dataset.

You need to download `mnist.npz` manually and place it in the project root directory.

You can get it from:
- https://keras.io/api/datasets/mnist/

Or via Python:

```python
from tensorflow.keras.datasets import mnist
mnist.load_data()
```

This will automatically download the dataset.

---

## ▶️ How to Run

Make sure you have Python 3 installed, then run:

```bash
python main.py
```

---

## 🛠 Requirements

- Python 3.x  
- NumPy  

(Optional, if used in your environment)  
- TensorFlow (only for dataset loading)

---

## 🎯 Educational Purpose

This project is for **learning and educational purposes**, focusing on understanding how deep neural networks work internally rather than achieving state-of-the-art performance.

---

## ✨ Author

Sama Fahandezh  
Deep Learning Class Project
