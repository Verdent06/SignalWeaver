export type ScoreBreakdown = {
  fundamental_score: number
  sentiment_score: number
  mpnet_score: number
  llm_score: number
  macro_score: number
  composite_score: number
  weights_applied: Record<string, number>
}

export type AnalyzeResponse = {
  ticker: string
  company_name: string | null
  sector: string | null
  breakdown: ScoreBreakdown
  rationale: string
  article_count: number
  disclaimer: string
}

export type HistoryItem = {
  id: number
  ticker: string
  computed_at: string
  fundamental_score: number | null
  sentiment_score: number | null
  mpnet_score: number | null
  llm_score: number | null
  macro_score: number | null
  composite_score: number | null
  rationale: string | null
}

export type SearchHit = {
  id: number
  ticker: string
  source_text: string
  created_at: string | null
  distance: number
  similarity: number
}

export type RecentTicker = {
  ticker: string
  name: string | null
  sector: string | null
  composite_score: number | null
  computed_at: string | null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? JSON.stringify(body)
    } catch {
      /* ignore */
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return res.json() as Promise<T>
}

export function analyzeTicker(ticker: string) {
  return request<AnalyzeResponse>(`/analyze/${encodeURIComponent(ticker)}`, {
    method: 'POST',
  })
}

export function fetchHistory(ticker: string, limit = 50) {
  return request<{ ticker: string; scores: HistoryItem[] }>(
    `/history/${encodeURIComponent(ticker)}?limit=${limit}`,
  )
}

export function semanticSearch(q: string, opts?: { ticker?: string; limit?: number }) {
  const params = new URLSearchParams({ q, limit: String(opts?.limit ?? 10) })
  if (opts?.ticker) params.set('ticker', opts.ticker)
  return request<{
    query: string
    result_count: number
    ticker_filter: string | null
    results: SearchHit[]
  }>(`/search?${params}`)
}

export function fetchRecentTickers(limit = 12) {
  return request<{ tickers: RecentTicker[] }>(`/tickers/recent?limit=${limit}`)
}
