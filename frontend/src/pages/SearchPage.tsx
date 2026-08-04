import { useEffect, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { semanticSearch, type SearchHit } from '../api'

export function SearchPage() {
  const [params, setParams] = useSearchParams()
  const [q, setQ] = useState(params.get('q') ?? '')
  const [ticker, setTicker] = useState(params.get('ticker') ?? '')
  const [hits, setHits] = useState<SearchHit[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [searched, setSearched] = useState(false)

  async function runSearch(query: string, tickerFilter: string) {
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    setSearched(true)
    try {
      const res = await semanticSearch(query.trim(), {
        ticker: tickerFilter.trim() || undefined,
        limit: 15,
      })
      setHits(res.results)
    } catch (err) {
      setHits([])
      setError(err instanceof Error ? err.message : 'Search failed')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    const initialQ = params.get('q')
    const initialTicker = params.get('ticker') ?? ''
    if (initialQ) {
      void runSearch(initialQ, initialTicker)
    }
    // intentionally once on mount for deep links
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    const next = new URLSearchParams()
    if (q.trim()) next.set('q', q.trim())
    if (ticker.trim()) next.set('ticker', ticker.trim().toUpperCase())
    setParams(next)
    void runSearch(q, ticker)
  }

  return (
    <div>
      <h1 className="page-title">Semantic search</h1>
      <p className="muted" style={{ marginBottom: '1.25rem', maxWidth: '36rem' }}>
        Cosine similarity over stored news embeddings (pgvector + MPNet 768-d).
        Run an analysis first so there is something to search.
      </p>

      <form className="ticker-form" onSubmit={onSubmit} style={{ maxWidth: '40rem' }}>
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="e.g. supply chain disruption"
          aria-label="Search query"
        />
        <input
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
          placeholder="Ticker (opt.)"
          aria-label="Optional ticker filter"
          style={{ maxWidth: '7.5rem' }}
        />
        <button className="btn" type="submit" disabled={loading || !q.trim()}>
          {loading ? 'Searching…' : 'Search'}
        </button>
      </form>

      {error && <div className="error">{error}</div>}

      {searched && !loading && !error && hits.length === 0 && (
        <p className="muted" style={{ marginTop: '1rem' }}>
          No matches. Analyze a ticker to populate embeddings, or widen the query.
        </p>
      )}

      <div className="panel" style={{ marginTop: '1.25rem' }}>
        {hits.map((h) => (
          <div className="search-hit" key={h.id}>
            <div className="meta">
              <Link to={`/t/${h.ticker}`}>{h.ticker}</Link>
              <span>similarity {h.similarity.toFixed(3)}</span>
              {h.created_at && (
                <span>{new Date(h.created_at).toLocaleDateString()}</span>
              )}
            </div>
            <div>{h.source_text}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
