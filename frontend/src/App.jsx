import React, { useState } from 'react';
import axios from 'axios';
import './App.css';
// import { ReactComponent as Logo } from './logo.svg';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  // API endpoint
  const API_ENDPOINT = 'http://127.0.0.1:8000/predict';

  const handleFileChange = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedFile(file);
      setResult(null); // Reset previous result
      setError(null); // Reset previous error

      // Create a preview
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(file);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setError('Please select an image file first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', selectedFile);

    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await axios.post(API_ENDPOINT, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      setResult(response.data);
    } catch (err) {
      console.error('Prediction API error:', err);
      setError('Failed to get a prediction. Please ensure the backend server is running and accessible.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    // Reset file input
    document.getElementById('file-input').value = '';
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>Skin Disease Classifier</h1>
        <p className="subtitle">Powered by Deep Learning Techniques</p>
      </header>
      <main className="content">
        <div className="card">
          <h2>Upload an Image</h2>
          <p>Choose a JPG or PNG image of a skin lesion to classify it.</p>
          
          <div className="upload-section">
            <input id="file-input" type="file" accept="image/png, image/jpeg" onChange={handleFileChange} />
            {preview && (
              <div className="preview-container">
                <img src={preview} alt="Selected preview" className="preview-image" />
              </div>
            )}
          </div>

          <div className="button-group">
            <button onClick={handleUpload} disabled={!selectedFile || isLoading}>
              {isLoading ? 'Analyzing...' : 'Classify'}
            </button>
            <button className="clear-button" onClick={handleClear} disabled={!selectedFile && !result}>
              Clear
            </button>
          </div>

          {error && <div className="error-message">{error}</div>}

          {isLoading && <div className="loader"></div>}

          {result && (
            <div className="result-card">
              <h3>Analysis Complete</h3>
              <div className="result-item">
                <span className="result-label">Prediction:</span>
                <span className="result-value prediction">{result.prediction}</span>
              </div>
              <div className="result-item">
                <span className="result-label">Confidence:</span>
                <span className="result-value confidence">{result.confidence}</span>
              </div>
            </div>
          )}
        </div>
      </main>
      <footer className="App-footer">
        <p>A Project by {`MrCoyote2075 (Dhanush)`}</p>
        {/* <Logo className="App-logo" /> */}
      </footer>
    </div>
  );
}

export default App;