<p align="center"><img src="docs/assets/banner.png" alt="pytorch-cifer10-2.py: A convolutional neural network that classifies CIFAR-10 images with PyTorch" width="880"></p>
<p align="center"><strong>A convolutional neural network that classifies CIFAR-10 images with PyTorch</strong></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/github/license/conao3/pytorch-cifer10-2.py" alt="License"></a> <a href="https://github.com/conao3/pytorch-cifer10-2.py/stargazers"><img src="https://img.shields.io/github/stars/conao3/pytorch-cifer10-2.py?style=flat" alt="GitHub stars"></a></p>
<p align="center"><a href="#installation">Installation</a> | <a href="#usage">Usage</a> | <a href="#license">License</a></p>

Building an end-to-end image classification experiment in PyTorch benefits from keeping the model definition, dataset loaders, training loop, and scoring utilities clearly separated. `pytorch-cifer10-2.py` implements a compact CNN for 32x32 RGB CIFAR-10 images alongside modular training and evaluation helpers.

## Installation

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/conao3/pytorch-cifer10-2.py.git
cd pytorch-cifer10-2.py
pip install torch torchvision numpy matplotlib scikit-learn
```

## Usage

Open `cnn.ipynb` in Jupyter to run the full CIFAR-10 training and evaluation workflow, or import the `Net` architecture directly from `network.py`:

```python
import torch
from network import Net

model = Net()
sample = torch.randn(1, 3, 32, 32)
logits = model(sample)
print(logits.shape)  # torch.Size([1, 10])
```

### Project Layout

- `network.py`: defines `Net`, a CNN with 2 convolutional layers, max-pooling, and 3 fully connected layers for 32x32 RGB inputs.
- `datasets.py`: loads and prepares the CIFAR-10 training and test splits.
- `network_fit.py`: runs the training and validation loops.
- `score.py`: computes classification metrics and evaluation summaries.
- `cnn.ipynb`: interactive notebook combining data loading, training, and result visualization.

## License

Licensed under the [Apache-2.0 License](LICENSE). Copyright (c) conao3.
