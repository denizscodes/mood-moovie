import { useState } from 'react'

function App() {
  const [image, setImage] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  const handleImageChange = (e) => {
    const file = e.target.files[0]
    if (file) {
      setImage(file)
      const reader = new FileReader()
      reader.onloadend = () => {
        setPreview(reader.result)
      }
      reader.readAsDataURL(file)
    }
  }

  const analyzeEmotion = async () => {
    if (!image) return
    setLoading(true)
    
    try {
      const formData = new FormData();
      formData.append('file', image);
      
      const response = await fetch('http://localhost:8000/predict-full', {
        method: 'POST',
        body: formData
      });
      
      if (!response.ok) throw new Error('API hatası');
      
      const data = await response.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      alert("Backend'e bağlanılamadı. Lütfen backend sunucusunun (port 8000) çalıştığından emin olun.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <header className="header">
        <h1>MoodMovie AI</h1>
        <p>Yüz ifadenizi analiz edin, size en uygun filmi önerelim.</p>
      </header>

      <main className="main-grid">
        <section className="card">
          <div className="upload-section">
            <label className="dropzone" id="dropzone">
              {preview ? (
                <img src={preview} alt="Preview" className="preview-img" />
              ) : (
                <div style={{ textAlign: 'center' }}>
                  <p>📸 Bir fotoğraf yükleyin veya sürükleyin</p>
                  <p style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>PNG, JPG desteklenir</p>
                </div>
              )}
              <input type="file" hidden onChange={handleImageChange} accept="image/*" />
            </label>
            
            <button 
              className="btn" 
              onClick={analyzeEmotion} 
              disabled={!image || loading}
            >
              {loading ? "Analiz Ediliyor..." : "Duygu Analizi Yap"}
            </button>
          </div>
        </section>

        <section className="results-section">
          {result ? (
            <>
              <div className="card" style={{ marginBottom: '1rem' }}>
                <h2 style={{ marginBottom: '1rem' }}>Analiz Sonucu</h2>
                <div className="emotion-badge">{result.emotion}</div>
                <p style={{ marginTop: '1rem', color: 'var(--text-muted)' }}>
                  Modunuza göre harika öneriler hazırladık!
                </p>
              </div>

              <div className="movie-list">
                {result.recommendations.map(movie => (
                  <div key={movie.id} className="movie-card">
                    <div className="movie-poster">
                      🎬
                    </div>
                    <div className="movie-info">
                      <div className="movie-title">{movie.title}</div>
                      <div className="movie-genre">{movie.genre}</div>
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', minHeight: '300px', color: 'var(--text-muted)' }}>
              <p>Sonuçları görmek için bir fotoğraf analiz edin.</p>
            </div>
          )}
        </section>
      </main>
    </div>
  )
}

export default App
