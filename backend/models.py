import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionCNN(nn.Module):
    """
    CNN for Facial Emotion Recognition (FER-2013)
    Input: (1, 48, 48) - Grayscale
    Output: 7 classes (probabilities)
    """
    def __init__(self):
        super(EmotionCNN, self).__init__()
        # Conv Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Conv Block 2
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        # Fully Connected Layers
        # 48x48 -> 24x24 -> 12x12
        self.fc1 = nn.Linear(256 * 12 * 12, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 7) # 7 emotion classes

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout(x)
        
        # Block 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.dropout(x)
        
        x = x.view(-1, 256 * 12 * 12)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x

class HybridRecommenderANN(nn.Module):
    """
    Hybrid Recommender Model
    Combines Emotion Ouptut (7-dim) + Movie Features -> Predicted Rating
    """
    def __init__(self, movie_feature_dim=10):
        super(HybridRecommenderANN, self).__init__()
        # 7 (emotions) + movie_feature_dim
        input_dim = 7 + movie_feature_dim
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1) # Output: predicted rating (1-5)
        )

    def forward(self, emotion_probs, movie_features):
        # Concatenate emotion probabilities and movie features
        combined = torch.cat((emotion_probs, movie_features), dim=1)
        return self.net(combined)

if __name__ == "__main__":
    cnn = EmotionCNN()
    print(f"CNN Model Initialized: {cnn}")
    
    ann = HybridRecommenderANN(movie_feature_dim=10)
    print(f"ANN Model Initialized: {ann}")
