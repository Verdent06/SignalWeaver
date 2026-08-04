import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchHistory, type HistoryItem } from '../api'

export function HistoryPage() {
  const { ticker = '' } = useParams()
  const symbol = ticker.toUpperCase()
  const [scores, setScores] = useState<HistoryItem[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    fetchHistory(symbol)
      .then((res) => {
        if (!cancelled) setScores(res.scores)
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message)
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [symbol])

  const chartData = [...scores]
    .reverse()
    .map((s) => ({
      t: new Date(s.computed_at).toLocaleString(),
      composite: s.composite_score,
    }))

  return (
    <div>
      <div style={{ marginBottom: '1rem' }}>
        <Link to={`/t/${symbol}`}>← {symbol} dashboard</Link>
      </div>
      <h1 className="page-title">{symbol} history</h1>

      {loading && <p className="muted">Loading history…</p>}
      {error && <div className="error">{error}</div>}

      {!loading && !error && scores.length === 0 && (
        <p className="muted">No stored scores yet. Run an analysis first.</p>
      )}

      {chartData.length > 1 && (
        <div className="panel">
          <h2>Composite over time</h2>
          <div style={{ width: '100%', height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={chartData}>
                <CartesianGrid stroke="#2c3832" />
                <XAxis dataKey="t" hide />
                <YAxis domain={[-1, 1]} tick={{ fill: '#8fa397', fontSize: 12 }} />
                <Tooltip
                  contentStyle={{
                    background: '#171d1a',
                    border: '1px solid #2c3832',
                    color: '#e8efe9',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="composite"
                  stroke="#d4a84b"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {scores.length > 0 && (
        <div className="panel">
          <h2>Past runs</h2>
          <table className="table">
            <thead>
              <tr>
                <th>When</th>
                <th>Composite</th>
                <th>Fund</th>
                <th>Sent</th>
                <th>Macro</th>
              </tr>
            </thead>
            <tbody>
              {scores.map((s) => (
                <tr key={s.id}>
                  <td>{new Date(s.computed_at).toLocaleString()}</td>
                  <td>{s.composite_score?.toFixed(3) ?? '—'}</td>
                  <td>{s.fundamental_score?.toFixed(3) ?? '—'}</td>
                  <td>{s.sentiment_score?.toFixed(3) ?? '—'}</td>
                  <td>{s.macro_score?.toFixed(3) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
