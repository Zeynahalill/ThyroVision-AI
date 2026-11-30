
import { useState } from 'react'
import ImagingPage from './pages/ImagingPage'
import ResultsPage from './pages/ResultsPage'
import type { PredictionResponse } from './services/api'
import './App.css'

type Page = 'Imaging' | 'Models' | 'Results' | 'System'

function App() {
  const [activePage, setActivePage] = useState<Page>('Imaging')
  const [result, setResult] = useState<PredictionResponse | null>(null)

  return (
    <div className="app">
      <main>
        {activePage === 'Imaging' && (
          <ImagingPage result={result} onResult={setResult} />
        )}

        {activePage === 'Models' && (
          <div className="app-page">
            <h1>Models</h1>
            <p>Active model: Baseline U-Net V1</p>
            <p>Baseline U-Net is ready for inference.</p>
          </div>
        )}

        {activePage === 'Results' && (
          <ResultsPage result={result} />
        )}

        {activePage === 'System' && (
          <div className="app-page">
            <h1>System Status</h1>
            <p>Backend API: http://127.0.0.1:8000</p>
            <p>Segmentation Model: Baseline U-Net V1</p>
            <p>Mode: Research Prototype</p>
          </div>
        )}
      </main>

      <nav className="bottom-nav">
        {(['Imaging', 'Models', 'Results', 'System'] as Page[]).map((page) => (
          <button
            key={page}
            className={activePage === page ? 'nav-button active' : 'nav-button'}
            onClick={() => setActivePage(page)}
          >
            {page}
          </button>
        ))}
      </nav>

      <footer className="page-footer">
        THYROVISION AI · SYNTHETIC DEMO · RESEARCH ONLY
      </footer>
    </div>
  )
}

export default App
