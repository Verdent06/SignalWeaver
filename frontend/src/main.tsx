import { createRoot } from 'react-dom/client'
import App from './App'
import './index.css'

// StrictMode double-mounts effects in dev and fires /analyze twice in parallel.
// That races Finnhub + DB; keep single mount for this research tool UI.
createRoot(document.getElementById('root')!).render(<App />)
