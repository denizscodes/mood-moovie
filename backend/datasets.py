import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import os

from torchvision.datasets import ImageFolder

class EmotionDataset(Dataset):
    """
    FER-2013 Dataset organized in folders:
    data/train/angry, data/train/happy, etc.
    """
    def __init__(self, root_dir, transform=None):
        self.dataset = ImageFolder(root=root_dir, transform=transform)
        # Standardize labels to FER-2013 indices: 
        # 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
        self.label_mapping = {
            'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3, 
            'sad': 4, 'surprise': 5, 'neutral': 6
        }
        # ImageFolder classes are sorted alphabetically by default.
        # We need to ensure the targets match our mapping.
        self.class_to_idx = self.dataset.class_to_idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, original_label = self.dataset[idx]
        class_name = self.idx_to_class[original_label]
        target_label = self.label_mapping[class_name]
        return image, torch.tensor(target_label, dtype=torch.long)

def get_emotion_dataloaders(train_dir, test_dir, batch_size=64):
    """
    Helper to create Train and Validation DataLoaders from folders
    """
    train_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    val_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_dataset = EmotionDataset(train_dir, transform=train_transform)
    val_dataset = EmotionDataset(test_dir, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

class HybridRecommendationDataset(Dataset):
    """
    Dataset for the Hybrid ANN Recommender
    Combines:
    1. Emotion Probability Vector (7-dim)
    2. Movie/User Features
    3. Target Rating (1-5)
    """
    def __init__(self, features_df, target_col='rating'):
        self.features = features_df.drop(columns=[target_col]).values.astype(np.float32)
        self.targets = features_df[target_col].values.astype(np.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return x, y

if __name__ == "__main__":
    print("Dataset module initialized.")
    # Example usage (commented out until data is available):
    # train_loader, val_loader = get_emotion_dataloaders('data/fer2013.csv')
