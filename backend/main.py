from fastapi import FastAPI, UploadFile, File, HTTPException
import os
from fastapi.middleware.cors import CORSMiddleware
import torch
import io
from PIL import Image
import torchvision.transforms as transforms
import pandas as pd
import numpy as np

# Local imports
from models import EmotionCNN, HybridRecommenderANN
from recommender import KNNRetrieval

app = FastAPI(title="MoodMovie AI - Inference API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global models/engines
emotion_model = EmotionCNN()
# Load trained weights if available
if os.path.exists('emotion_cnn.pth'):
    print("Loading trained Emotion model weights...")
    emotion_model.load_state_dict(torch.load('emotion_cnn.pth', map_location=torch.device('cpu')))
emotion_model.eval() # Set to evaluation mode

recommender_engine = None 
ann_model = None

# Image transforms
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

@app.on_event("startup")
def load_models():
    global recommender_engine, ann_model
    # In a real scenario, we'd load .pth files here
    # For now, we use initialized models or mock loading
    print("Initializing Recommender Engine...")
    try:
        mock_profiles = pd.read_csv('data/user_features.csv').drop(columns=['rating'])
        recommender_engine = KNNRetrieval(n_neighbors=5)
        recommender_engine.fit(mock_profiles)
        
        movie_feat_dim = len(mock_profiles.columns) - 7
        ann_model = HybridRecommenderANN(movie_feature_dim=movie_feat_dim)
        # ann_model.load_state_dict(torch.load('ann_recommender.pth'))
    except Exception as e:
        print(f"Warning: Could not load data for recommender: {e}")

@app.post("/predict-full")
async def predict_full(file: UploadFile = File(...)):
    # 1. Vision Pipeline (CNN)
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    image_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        logits = emotion_model(image_tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]
        prediction = np.argmax(probs)
    
    emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
    detected_emotion = emotions[prediction]

    # 2. Retrieval & Ranking Pipeline (KNN + ANN)
    # Load real movies for the pool (Step 5.1)
    try:
        movies_df = pd.read_csv('movie-data/movies.csv')
        # Take a sample of 20 movies for ranking (to keep it fast)
        movie_pool = movies_df.sample(20).to_dict('records')
    except:
        movie_pool = [{"title": "Inception", "genres": "Action"}] # Fallback
    
    results = []
    for movie in movie_pool:
        # Mock features for the ANN (In reality, these would be pre-calculated)
        m_features = torch.randn(1, ann_model.net[0].in_features - 7) if ann_model else torch.zeros(1, 3)
        e_tensor = torch.tensor([probs], dtype=torch.float32)
        
        with torch.no_grad():
            if ann_model:
                score = ann_model(e_tensor, m_features).item()
            else:
                score = np.random.rand()
        
        results.append({
            "title": movie.get('title', 'Unknown'),
            "score": round(score * 10, 2),
            "genre": movie.get('genres', 'AI Recommended')
        })
    
    # Sort by score
    results = sorted(results, key=lambda x: x['score'], reverse=True)

    return {
        "emotion": detected_emotion,
        "probabilities": probs.tolist(),
        "recommendations": results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
