
# Facial Keypoint Detection with PyTorch

This project implements a Deep Learning model to detect 68 facial keypoints using a Convolutional Neural Network (CNN) built with PyTorch.

## Features
- **Custom PyTorch Dataset**: Efficient data loading and augmentation.
- **CNN Architecture**: Four convolutional layers followed by three fully connected layers.
- **MPS Support**: Accelerated training on Apple Silicon GPUs.
- **High-Resolution Visualizations**: Export results as high-DPI images for publication.

## Directory Structure
- `data/`: Contains training and test images/annotations.
- `notebooks/`: Jupyter Notebook version of the project.
- `src/`: Modular Python scripts for data loading, model definition, training, and testing.
- `results/`: High-resolution training loss plots and prediction visualizations.
- `models/`: Saved model weights (`.pt` files).

## Getting Started

### 1. Requirements
Install the dependencies using:
```bash
pip install -r requirements.txt
```

### 2. Training the Model
Run the training script to train the CNN for 20 epochs and save the weights/loss plot:
```bash
python src/train.py
```

### 3. Visualization
Generate a 2x2 grid of predictions on color test images:
```bash
python src/test_viz.py
```

## Dataset
The project uses the Udacity Facial Keypoint Detection Dataset based on the YouTube Faces Dataset.

## Results
Training achieves a low MSE loss on facial keypoint regression. Results are saved in the `results/` folder.
