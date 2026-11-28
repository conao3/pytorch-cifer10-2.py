<p align="center"><img src="docs/assets/banner.png" alt="pytorch-cifer10-2.py: A convolutional neural network that classifies CIFAR-10 images with PyTorch" width="880"></p>

<p align="center"><strong>A convolutional neural network that classifies CIFAR-10 images with PyTorch</strong></p>

<p align="center"><a href="LICENSE"><img src="https://img.shields.io/github/license/conao3/pytorch-cifer10-2.py" alt="License"></a> <a href="https://github.com/conao3/pytorch-cifer10-2.py/stargazers"><img src="https://img.shields.io/github/stars/conao3/pytorch-cifer10-2.py?style=flat" alt="GitHub stars"></a></p>

<p align="center"><a href="#installation">Installation</a> | <a href="#usage">Usage</a> | <a href="#license">License</a></p>

<h1>pytorch-cifer10-2.py</h1>

A convolutional neural network implementation for CIFAR-10 image classification using PyTorch.

## Overview

This project implements a CNN classifier for the CIFAR-10 dataset. The network architecture consists of convolutional layers followed by fully connected layers, designed for efficient image classification across 10 categories.

## Requirements

- Python 3.x
- PyTorch
- torchvision
- NumPy
- Matplotlib
- scikit-learn

## Installation

```bash
pip install torch torchvision numpy matplotlib scikit-learn
pip install segmentation-models-pytorch
```

For development:

```bash
pip install rope jedi flake8 autopep8 yapf black
```

## Project Structure

```
pytorch-cifer10-2.py/
├── network.py        # CNN model definition
├── network_fit.py    # Training routines
├── datasets.py       # Data loading utilities
├── score.py          # Evaluation metrics
├── score_calc.py     # Score calculations
├── savescore.py      # Score persistence
├── cnn.ipynb         # Jupyter notebook demo
└── Makefile          # Build automation
```

## Usage

The CNN architecture processes 32x32 RGB images through two convolutional layers with max pooling, followed by three fully connected layers for classification.

```python
from network import Net

model = Net()
```

## License

MIT License

Copyright (c) Naoya Yamashita

See [LICENSE](./LICENSE) for details.

## Author

Naoya Yamashita ([@conao3](https://github.com/conao3))
