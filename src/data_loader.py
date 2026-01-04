
import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class FacialKeypointsDataset(Dataset):
    """Facial Keypoint Dataset."""
    def __init__(self, csv_file, root_dir, transform=None):
        self.keypoints_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.keypoints_frame)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.keypoints_frame.iloc[idx, 0])
        image = cv2.imread(img_name)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Remove alpha channel if it exists
        if image.shape[2] == 4:
            image = image[:, :, 0:3]
            
        keypoints = self.keypoints_frame.iloc[idx, 1:].to_numpy()
        keypoints = keypoints.astype('float').reshape(-1, 2)
        sample = {'image': image, 'keypoints': keypoints}

        if self.transform:
            sample = self.transform(sample)

        return sample

class Normalize(object):
    """Normalize the color range to [0,1] and the keypoints to [-1, 1]."""
    def __call__(self, sample):
        image, keypoints = sample['image'], sample['keypoints']
        image_copy = np.copy(image)
        keypoints_copy = np.copy(keypoints)

        # Convert to grayscale
        image_copy = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        # Scale to [0, 1]
        image_copy = image_copy/255.0
        # Normalization of keypoints: mean = 100, std = 50
        keypoints_copy = (keypoints_copy - 100)/50.0

        return {'image': image_copy, 'keypoints': keypoints_copy}

class Rescale(object):
    """Rescale the image to a given size."""
    def __init__(self, output_size):
        assert isinstance(output_size, (int, tuple))
        self.output_size = output_size

    def __call__(self, sample):
        image, keypoints = sample['image'], sample['keypoints']
        h, w = image.shape[:2]
        if isinstance(self.output_size, int):
            new_h, new_w = self.output_size, self.output_size
        else:
            new_h, new_w = self.output_size
        new_h, new_w = int(new_h), int(new_w)
        
        img = cv2.resize(image, (new_w, new_h))
        keypoints = keypoints * [new_w / w, new_h / h]

        return {'image': img, 'keypoints': keypoints}

class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""
    def __call__(self, sample):
        image, keypoints = sample['image'], sample['keypoints']
        if len(image.shape) == 2:
            image = image.reshape(image.shape[0], image.shape[1], 1)
        # Swap color axis: H x W x C -> C x H x W
        image = image.transpose((2, 0, 1))
        return {'image': torch.from_numpy(image).float(),
                'keypoints': torch.from_numpy(keypoints).float()}
