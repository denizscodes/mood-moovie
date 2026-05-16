import pandas as pd
import numpy as np
import os

def process_movielens(input_dir='movie-data', output_dir='data'):
    print(f"MovieLens verileri işleniyor (Kaynak: {input_dir})...")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    try:
        movies = pd.read_csv(os.path.join(input_dir, 'movies.csv'))
        ratings = pd.read_csv(os.path.join(input_dir, 'ratings.csv'))
    except FileNotFoundError as e:
        print(f"Hata: Dosya bulunamadı! {e}")
        return

    # 1. Genres One-Hot Encoding
    genres = movies['genres'].str.get_dummies(sep='|')
    movies_processed = pd.concat([movies, genres], axis=1)
    
    # 2. Merge Ratings and Movies
    data = pd.merge(ratings, movies_processed, on='movieId')
    
    # 3. Duygu Vektörü Simülasyonu (Modelleme için)
    # Gerçek veride duygu-puan eşleşmesi olmadığı için rastgele dağılım ekliyoruz
    # Bu modelin 'eğitilebilir' olmasını sağlar.
    n_samples = len(data)
    for i in range(7):
        data[f'e_{i}'] = np.random.rand(n_samples)
        
    # 4. Özellik Seçimi
    # En yaygın türleri seçelim
    common_genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi']
    # Mevcut olanları kontrol et
    available_genres = [g for g in common_genres if g in data.columns]
    
    feature_cols = [f'e_{i}' for i in range(7)] + available_genres + ['rating']
    final_df = data[feature_cols].dropna()
    
    final_df.to_csv(os.path.join(output_dir, 'user_features.csv'), index=False)
    print(f"Başarılı! {len(final_df)} satırlık profil matrisi 'data/user_features.csv' olarak kaydedildi.")

if __name__ == "__main__":
    process_movielens()
