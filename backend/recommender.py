import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import numpy as np
from models import HybridRecommenderANN
from datasets import HybridRecommendationDataset
from torch.utils.data import DataLoader

class KNNRetrieval:
    """
    Step 3.2: KNN Similarity Engine for finding similar user profiles
    """
    def __init__(self, n_neighbors=10):
        self.model = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        self.user_profiles = None

    def fit(self, user_profiles_df):
        # user_profiles_df should have [emotion_probs_7dim, user_features...]
        self.user_profiles = user_profiles_df
        self.model.fit(user_profiles_df.values)

    def retrieve(self, query_vector):
        distances, indices = self.model.kneighbors([query_vector])
        return self.user_profiles.iloc[indices[0]]

def train_ann_recommender(features_df, num_epochs=30, batch_size=32, lr=0.001):
    """
    Step 4.2: ANN Training Loop for Hybrid Ranking
    """
    dataset = HybridRecommendationDataset(features_df)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # movie_feature_dim calculation (excluding target rating and 7 emotion dims)
    # feature_df columns: [e1, e2, e3, e4, e5, e6, e7, f1, f2..., target]
    movie_feature_dim = len(features_df.columns) - 8 # 7 emotions + 1 target
    
    model = HybridRecommenderANN(movie_feature_dim=movie_feature_dim).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    print(f"Starting ANN Training (Hybrid Recommender)...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device).view(-1, 1)
            
            optimizer.zero_grad()
            # Split features into emotions and movie features
            emotions = batch_x[:, :7]
            movie_features = batch_x[:, 7:]
            
            outputs = model(emotions, movie_features)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(loader):.4f}")
            
    torch.save(model.state_dict(), 'ann_recommender.pth')
    print("--> Hybrid ANN Model saved to ann_recommender.pth")
    return model

if __name__ == "__main__":
    print("Recommender module (KNN + ANN) initialized.")
    # Example usage:
    # knn = KNNRetrieval()
    # model = train_ann_recommender(dummy_df)
