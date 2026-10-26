import { useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/predict";

function App() {
  const [review, setReview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const wordCount = review.trim()
    ? review.trim().split(/\s+/).length
    : 0;

  async function analyzeSentiment() {
    if (!review.trim() || loading) return;

    setLoading(true);
    setResult(null);
    setError("");

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text: review }),
      });

      if (!response.ok) {
        throw new Error(`Request failed: ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  function useExample(text) {
    setReview(text);
    setResult(null);
    setError("");
  }

  const isPositive = result?.sentiment === "positive";

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <span className="brand-icon">◈</span>
          <span>SentimentAI</span>
        </div>
        <span className="project-tag">MOVIE REVIEW ANALYZER</span>
      </header>

      <main className="main">
        <div className="hero">
          <span className="eyebrow">
            ✦ AI-POWERED SENTIMENT ANALYSIS
          </span>

          <h1>
            Every review tells
            <br />
            <span>a story.</span>
          </h1>

          <p>
            Discover the sentiment behind movie reviews
            using a deep learning model powered by PyTorch.
          </p>
        </div>

        <section className="input-card">
          <div className="section-heading">
            <div>
              <h2>Your movie review</h2>
              <p>What did you think about the movie?</p>
            </div>

            <span className="word-counter">
              {wordCount} words
            </span>
          </div>

          <textarea
            value={review}
            onChange={(e) => {
              setReview(e.target.value);
              setResult(null);
              setError("");
            }}
            placeholder="The movie was absolutely incredible! The performances were amazing..."
            rows={7}
          />

          <div className="examples">
            <span>Try an example:</span>

            <button
              className="example-btn"
              onClick={() =>
                useExample(
                  "This movie was fantastic! I loved the acting, cinematography, and storyline."
                )
              }
            >
              Positive review
            </button>

            <button
              className="example-btn"
              onClick={() =>
                useExample(
                  "The movie was boring and disappointing. The plot made no sense."
                )
              }
            >
              Negative review
            </button>
          </div>

          {error && <p className="error">{error}</p>}

          <button
            className="analyze-btn"
            onClick={analyzeSentiment}
            disabled={loading || !review.trim()}
          >
            {loading ? "Analyzing..." : "✦ Analyze Sentiment"}
          </button>
        </section>

        {result && (
          <section
            className={`result-card ${isPositive ? "positive" : "negative"
              }`}
          >
            <div className="result-header">
              <h2>Prediction Result</h2>
              <span className="result-tag">
                ANALYSIS COMPLETE
              </span>
            </div>

            <div className="result-content">
              <div className="sentiment-display">
                <span className="sentiment-icon">
                  {isPositive ? "✦" : "◆"}
                </span>

                <div>
                  <span className="result-label">
                    Detected sentiment
                  </span>

                  <h3>
                    {isPositive ? "Positive" : "Negative"}
                  </h3>
                </div>
              </div>

              <div className="metrics">
                <div className="metric">
                  <div className="metric-heading">
                    <span>Confidence</span>
                    <strong>
                      {(result.confidence * 100).toFixed(2)}%
                    </strong>
                  </div>

                  <div className="progress-track">
                    <div
                      className="progress-fill confidence-fill"
                      style={{
                        width: `${result.confidence * 100}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="metric">
                  <div className="metric-heading">
                    <span>Positive probability</span>
                    <strong>
                      {(
                        result.probability_positive * 100
                      ).toFixed(2)}
                      %
                    </strong>
                  </div>

                  <div className="progress-track">
                    <div
                      className="progress-fill probability-fill"
                      style={{
                        width: `${result.probability_positive * 100
                          }%`,
                      }}
                    />
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}

        <footer>
          Built with React, FastAPI & PyTorch
        </footer>
      </main>
    </div>
  );
}

export default App;