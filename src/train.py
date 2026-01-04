
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from data_loader import FacialKeypointsDataset, Rescale, Normalize, ToTensor
from model import Net

def train_net(n_epochs, train_loader, device, model, criterion, optimizer):
    training_loss = []
    
    for epoch in range(n_epochs):
        running_loss = 0.0
        model.train()
        
        for batch_i, data in enumerate(train_loader):
            images = data['image'].to(device)
            keypoints = data['keypoints'].to(device)
            keypoints = keypoints.view(keypoints.size(0), -1)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, keypoints)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        
        avg_loss = running_loss/len(train_loader)
        training_loss.append(avg_loss)
        print(f'Epoch {epoch+1}/{n_epochs}, Loss: {avg_loss:.6f}')
        
    return training_loss

def save_loss_plot(training_loss, filename='results/training_loss.png'):
    plt.figure(figsize=(10, 6))
    plt.plot(training_loss, 'r-o')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MSE)')
    plt.title('Training Loss per Epoch')
    plt.grid(True)
    plt.savefig(filename, dpi=300)
    print(f"Loss plot saved to {filename}")

if __name__ == "__main__":
    # Hyperparameters
    EPOCHS = 20
    BATCH_SIZE = 32
    LR = 0.001
    
    # Device
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    # Data
    data_transform = transforms.Compose([Rescale(224), Normalize(), ToTensor()])
    train_dataset = FacialKeypointsDataset(csv_file='data/training_frames_keypoints.csv',
                                           root_dir='data/training/',
                                           transform=data_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Model, Criterion, Optimizer
    model = Net().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Train
    losses = train_net(EPOCHS, train_loader, device, model, criterion, optimizer)
    
    # Save Model
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), 'models/keypoints_model.pt')
    print("Model saved to models/keypoints_model.pt")
    
    # Plot
    save_loss_plot(losses)
