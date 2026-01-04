
import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from data_loader import FacialKeypointsDataset, Rescale, Normalize, ToTensor
from model import Net

def show_keypoints(image, keypoints, axis):
    """Show image with keypoints."""
    axis.imshow(image)
    axis.scatter(keypoints[:, 0], keypoints[:, 1], s=20, marker='.', c='m')

def visualize_results(model, device, n_samples=4):
    # Data for model input
    data_transform = transforms.Compose([Rescale(224), Normalize(), ToTensor()])
    test_dataset = FacialKeypointsDataset(csv_file='data/test_frames_keypoints.csv',
                                          root_dir='data/test/',
                                          transform=data_transform)
    
    # Data for color visualization
    color_transform = transforms.Compose([Rescale(224)])
    test_dataset_color = FacialKeypointsDataset(csv_file='data/test_frames_keypoints.csv',
                                                root_dir='data/test/',
                                                transform=color_transform)

    model.eval()
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()
    
    indices = np.random.choice(len(test_dataset), n_samples, replace=False)

    with torch.no_grad():
        for i, idx in enumerate(indices):
            # Model prediction
            sample_model = test_dataset[idx]
            image_tensor = sample_model['image'].to(device).unsqueeze(0)
            output = model(image_tensor)
            output = output.view(68, 2).cpu().numpy()
            output = output * 50.0 + 100.0 # Denormalize
            
            # Color original
            sample_color = test_dataset_color[idx]
            color_img = sample_color['image']
            
            show_keypoints(color_img, output, axes[i])
            axes[i].set_title(f"Sample {idx}")
            axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('results/test_results_grid.png', dpi=300)
    print("Grid results saved to results/test_results_grid.png")

if __name__ == "__main__":
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = Net().to(device)
    
    # Load model if exists
    try:
        model.load_state_dict(torch.load('models/keypoints_model.pt', map_location=device))
        print("Loaded model weights.")
    except:
        print("Model file not found, using uninitialized model for visualization.")
        
    visualize_results(model, device)
