import { useState } from "react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";

const MODES = {
  bm25: {
    name: "BM25",
    description: "Exact keyword matching",
  },
  semantic: {
    name: "Semantic",
    description: "Meaning-based search",
  },
  hybrid: {
    name: "Hybrid",
    description: "BM25 + semantic ranking",
  },
};

function highlightText(text, query) {
  if (!query.trim()) {
    return text;
  }

  const words = query
    .trim()
    .split(/\s+/)
    .filter((word) => word.length > 2);

  if (words.length === 0) {
    return text;
  }

  const escapedWords = words.map((word) =>
    word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  );

  const regex = new RegExp(
    `(${escapedWords.join("|")})`,
    "gi"
  );

  const parts = text.split(regex);

  return parts.map((part, index) => {
    const matches = words.some(
      (word) =>
        part.toLowerCase() === word.toLowerCase()
    );

    if (matches) {
      return <mark key={index}>{part}</mark>;
    }

    return part;
  });
}

function App() {
  const [query, setQuery] = useState("");
  const [searchedQuery, setSearchedQuery] =
    useState("");
  const [mode, setMode] = useState("hybrid");
  const [results, setResults] = useState([]);
  const [latency, setLatency] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function search(searchQuery = query) {
    const cleanQuery = searchQuery.trim();

    if (!cleanQuery) {
      return;
    }

    setLoading(true);
    setError("");
    setSearchedQuery(cleanQuery);
    setLatency(null);

    try {
      const params = new URLSearchParams({
        q: cleanQuery,
        mode,
        top_k: "10",
      });

      const response = await fetch(
        `${API_BASE}/search?${params.toString()}`
      );

      if (!response.ok) {
        throw new Error("Search failed");
      }

      const data = await response.json();

      setResults(data.results);
      setLatency(data.latency_ms);
    } catch {
      setError(
        "Could not reach the FinSearch API. Make sure the backend is running."
      );

      setResults([]);
      setLatency(null);
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    search();
  }

  function handleExample(example) {
    setQuery(example);
    search(example);
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="logo">F</div>

            <div>
              <h1>FinSearch</h1>
              <p>
                Search public company SEC filings
              </p>
            </div>
          </div>

          <div className="dataset-badge">
            36,599 passages
          </div>
        </div>
      </header>

      <section className="search-section">
        <div className="search-container">
          <form
            className="search-form"
            onSubmit={handleSubmit}
          >
            <div className="input-wrapper">
              <span className="search-icon">
                ⌕
              </span>

              <input
                type="text"
                value={query}
                onChange={(event) =>
                  setQuery(event.target.value)
                }
                placeholder="Search SEC filings..."
                autoFocus
              />

              <button
                className="search-button"
                type="submit"
                disabled={loading}
              >
                {loading
                  ? "Searching..."
                  : "Search"}
              </button>
            </div>

            <div className="mode-row">
              <div className="mode-selector">
                {Object.entries(MODES).map(
                  ([key, value]) => (
                    <button
                      type="button"
                      key={key}
                      className={
                        mode === key
                          ? "mode active"
                          : "mode"
                      }
                      onClick={() =>
                        setMode(key)
                      }
                    >
                      {value.name}
                    </button>
                  )
                )}
              </div>

              <span className="mode-description">
                {MODES[mode].description}
              </span>
            </div>
          </form>
        </div>
      </section>

      <main className="content">
        {error && (
          <div className="error">
            {error}
          </div>
        )}

        {!loading &&
          results.length === 0 &&
          !error && (
            <section className="empty-state">
              <div className="empty-icon">
                ⌕
              </div>

              <h2>
                Search across SEC filings
              </h2>

              <p>
                Find financial disclosures using
                lexical, semantic, or hybrid
                retrieval across 50 public
                companies.
              </p>

              <div className="examples">
                {[
                  "AI infrastructure spending",
                  "cybersecurity risk",
                  "cloud computing revenue",
                ].map((example) => (
                  <button
                    key={example}
                    onClick={() =>
                      handleExample(example)
                    }
                  >
                    {example}
                  </button>
                ))}
              </div>
            </section>
          )}

        {loading && (
          <div className="loading-state">
            <div className="spinner" />
            <p>Searching SEC filings...</p>
          </div>
        )}

        {!loading && results.length > 0 && (
          <section>
            <div className="results-header">
              <div>
                <h2>
                  Results for “{searchedQuery}”
                </h2>

                <p>
                  {results.length} ranked passages
                  {latency !== null && (
                    <>
                      {" "}• {latency.toFixed(2)} ms
                    </>
                  )}
                </p>
              </div>

              <span className="retrieval-badge">
                {MODES[mode].name}
              </span>
            </div>

            <div className="results">
              {results.map(
                (result, index) => (
                  <article
                    className="result-card"
                    key={`${result.accession_number}-${result.chunk_index}`}
                  >
                    <div className="result-header">
                      <div className="result-identity">
                        <span className="rank">
                          {index + 1}
                        </span>

                        <div>
                          <div className="ticker-row">
                            <span className="ticker">
                              {result.ticker}
                            </span>

                            <span className="form">
                              {result.form}
                            </span>
                          </div>

                          <h3>
                            {result.company_name}
                          </h3>
                        </div>
                      </div>

                      <span className="score">
                        score{" "}
                        {Number(
                          result.score
                        ).toFixed(4)}
                      </span>
                    </div>

                    <div className="metadata">
                      <span>
                        {result.filing_date}
                      </span>

                      <span className="dot">
                        •
                      </span>

                      <span>
                        Passage{" "}
                        {result.chunk_index}
                      </span>
                    </div>

                    <p className="snippet">
                      {highlightText(
                        result.snippet,
                        searchedQuery
                      )}
                    </p>

                    <div className="card-footer">
                      <a
                        href={result.source_url}
                        target="_blank"
                        rel="noreferrer"
                      >
                        View original SEC filing
                        <span>↗</span>
                      </a>
                    </div>
                  </article>
                )
              )}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;