
import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        
        # Conv layers
        self.conv1 = nn.Conv2d(1, 32, 5)  # (224-5)/1 + 1 = 220, pool -> 110
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, 3) # (110-3)/1 + 1 = 108, pool -> 54
        self.conv3 = nn.Conv2d(64, 128, 3) # (54-3)/1 + 1 = 52, pool -> 26
        self.conv4 = nn.Conv2d(128, 256, 3) # (26-3)/1 + 1 = 24, pool -> 12
        
        # FC layers
        self.fc1 = nn.Linear(256 * 12 * 12, 1000)
        self.fc2 = nn.Linear(1000, 500)
        self.fc3 = nn.Linear(500, 136) # 68 points * 2 coordinates
        
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = self.pool(torch.relu(self.conv4(x)))
        
        x = x.view(x.size(0), -1)
        
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.dropout(torch.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x
