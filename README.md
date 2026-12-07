# MNIST Digit Classification with PyTorch

A Jupyter notebook that builds a handwritten-digit classifier step by step, from inspecting MNIST images to training a small convolutional neural network (CNN). It also uses the CNN's learned feature maps for a simple anomaly detection experiment.

## Run the notebook

1. In a Python virtual environment, install the dependencies:

   ```bash
   python -m pip install torch torchvision matplotlib jupyter
   ```

2. Open [mnist_digit_classification.ipynb](mnist_digit_classification.ipynb) in Jupyter or VS Code, select that environment as the notebook kernel, and run the cells from top to bottom. The notebook downloads MNIST into `data/` on the first run. The models run on the CPU.

## Results

| Model | MNIST test accuracy | Correct predictions |
| --- | ---: | ---: |
| Linear classifier | 86.64% | 8,664 / 10,000 |
| Small CNN | 90.13% | 9,013 / 10,000 |

These are the results of the saved run after one full training epoch per model. The linear classifier also received a few introductory updates before its full epoch. Random initialization and shuffling can change the results on reruns.

## Feature maps and anomaly detection

The notebook visualizes the CNN's feature maps and averages the pooled maps of 100 training images labeled **5** to build a reference. An image's anomaly score is the mean squared difference between its pooled maps and that reference. The threshold is the 95th percentile of scores from 200 separate, unrotated fives.

On a separate evaluation group, the threshold flagged **2 of 100 unrotated fives** and **54 of their 100 copies rotated by 45°**. This experiment measures sensitivity to one artificial transformation of one digit.
