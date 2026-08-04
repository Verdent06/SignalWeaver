import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { analyzeTicker, type AnalyzeResponse } from '../api'
import { BreakdownChart } from '../components/BreakdownChart'

export function AnalyzePage() {
  const { ticker = '' } = useParams()
  const symbol = ticker.toUpperCase()
  const [data, setData] = useState<AnalyzeResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError(null)
    setData(null)

    analyzeTicker(symbol)
      .then((res) => {
        if (!cancelled) setData(res)
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message || 'Analysis failed')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [symbol])

  if (loading) {
    return (
      <p className="muted">
        Running research pipeline for <strong>{symbol}</strong>…
        Fetch → Classify → Embed → Score → Explain. This can take a minute.
      </p>
    )
  }

  if (error) {
    return (
      <div>
        <div className="error">{error}</div>
        <Link to="/">← Back</Link>
      </div>
    )
  }

  if (!data) return null

  const score = data.breakdown.composite_score
  const scoreColor = score >= 0 ? 'var(--positive)' : 'var(--negative)'

  return (
    <div>
      <div style={{ marginBottom: '1rem' }}>
        <Link to="/">← Home</Link>
        {' · '}
        <Link to={`/t/${symbol}/history`}>History</Link>
        {' · '}
        <Link to={`/search?ticker=${symbol}`}>Search news</Link>
      </div>

      <h1 className="page-title">
        {data.company_name ?? data.ticker}{' '}
        <span className="muted">({data.ticker})</span>
      </h1>
      <p className="muted" style={{ marginTop: '-0.5rem' }}>
        {data.sector ?? 'Unknown sector'} · {data.article_count} news article
        {data.article_count === 1 ? '' : 's'}
      </p>

      <div className="score-hero" style={{ marginTop: '1.25rem' }}>
        <div className="panel composite">
          <div className="muted">Composite research score</div>
          <div className="value" style={{ color: scoreColor }}>
            {score.toFixed(3)}
          </div>
          <div className="meta">Range −1 to +1 · signal mix, not advice</div>
        </div>
        <div className="panel">
          <h2>Signal breakdown</h2>
          <BreakdownChart breakdown={data.breakdown} />
        </div>
      </div>

      <div className="panel">
        <h2>Research rationale</h2>
        <p className="rationale">{data.rationale}</p>
      </div>

      <p className="disclaimer">{data.disclaimer}</p>
    </div>
  )
}
