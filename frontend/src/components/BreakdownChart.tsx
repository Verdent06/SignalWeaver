import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Cell,
} from 'recharts'
import type { ScoreBreakdown } from '../api'

const LABELS: { key: keyof ScoreBreakdown; label: string }[] = [
  { key: 'fundamental_score', label: 'Fundamentals' },
  { key: 'sentiment_score', label: 'Sentiment' },
  { key: 'macro_score', label: 'Macro' },
  { key: 'mpnet_score', label: 'MPNet' },
  { key: 'llm_score', label: 'LLM sent.' },
]

export function BreakdownChart({ breakdown }: { breakdown: ScoreBreakdown }) {
  const data = LABELS.map(({ key, label }) => ({
    name: label,
    score: Number(breakdown[key] ?? 0),
  }))

  return (
    <div style={{ width: '100%', height: 240 }}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid stroke="#2c3832" vertical={false} />
          <XAxis dataKey="name" tick={{ fill: '#8fa397', fontSize: 12 }} axisLine={false} />
          <YAxis
            domain={[-1, 1]}
            tick={{ fill: '#8fa397', fontSize: 12 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            contentStyle={{
              background: '#171d1a',
              border: '1px solid #2c3832',
              borderRadius: 6,
              color: '#e8efe9',
            }}
            formatter={(value) => [Number(value).toFixed(3), 'score']}
          />
          <Bar dataKey="score" radius={[4, 4, 0, 0]}>
            {data.map((entry) => (
              <Cell
                key={entry.name}
                fill={entry.score >= 0 ? '#5cb88a' : '#d07070'}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
