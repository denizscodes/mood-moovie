import pandas as pd
import numpy as np
import os

def create_mock_data():
    if not os.path.exists('backend/data'):
        os.makedirs('backend/data')
    
    # Mock FER-2013 (Just 10 rows for testing structures)
    print("Creating mock FER-2013 data...")
    emotions = [0, 1, 2, 3, 4, 5, 6]
    pixels = [" ".join([str(np.random.randint(0, 255)) for _ in range(48*48)]) for _ in range(10)]
    df_fer = pd.DataFrame({'emotion': np.random.choice(emotions, 10), 'pixels': pixels})
    df_fer.to_csv('backend/data/fer2013.csv', index=False)
    
    # Mock MovieLens / User-Feature Matrix
    print("Creating mock MovieLens data...")
    # 7 emotions + 3 movie features + 1 rating
    cols = [f'e_{i}' for i in range(7)] + ['genre_action', 'genre_comedy', 'genre_drama', 'rating']
    data = np.random.rand(20, len(cols))
    data[:, -1] = np.random.randint(1, 6, 20) # Ratings 1-5
    df_movies = pd.DataFrame(data, columns=cols)
    df_movies.to_csv('backend/data/user_features.csv', index=False)
    
    print("Mock data created successfully in backend/data/")

if __name__ == "__main__":
    create_mock_data()
