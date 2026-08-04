import { useEffect, useState, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { fetchRecentTickers, type RecentTicker } from '../api'

export function HomePage() {
  const navigate = useNavigate()
  const [ticker, setTicker] = useState('')
  const [recent, setRecent] = useState<RecentTicker[]>([])

  useEffect(() => {
    fetchRecentTickers()
      .then((r) => setRecent(r.tickers))
      .catch(() => setRecent([]))
  }, [])

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    const t = ticker.trim().toUpperCase()
    if (!t) return
    navigate(`/t/${encodeURIComponent(t)}`)
  }

  return (
    <section className="hero">
      <h1>SignalWeaver</h1>
      <p>
        Multi-signal research scores from fundamentals, macro context, and news
        sentiment — with a transparent breakdown of what drove the result.
        Research assistant only; not investment advice.
      </p>

      <form className="ticker-form" onSubmit={onSubmit}>
        <input
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
          placeholder="Enter ticker (e.g. AAPL)"
          aria-label="Ticker symbol"
          autoFocus
        />
        <button className="btn" type="submit">
          Analyze
        </button>
      </form>

      <div className="chip-row">
        {recent.map((t) => (
          <Link key={t.ticker} className="chip" to={`/t/${t.ticker}`}>
            {t.ticker}
            {t.composite_score != null
              ? ` · ${t.composite_score.toFixed(2)}`
              : ''}
          </Link>
        ))}
      </div>

      <p className="disclaimer">
        SignalWeaver explains what the signals say and why. It does not generate
        buy, sell, or hold recommendations.
      </p>
    </section>
  )
}
