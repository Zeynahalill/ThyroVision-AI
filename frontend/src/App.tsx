

import { useState } from 'react'
import ImagingPage from './pages/ImagingPage'
import ResultsPage from './pages/ResultsPage'
import type { PredictionResponse } from './services/api'
import './App.css'

type Page = 'Imaging' | 'Models' | 'Results' | 'System'

const models = [
  { id: 'baseline_unet_v1', label: 'Baseline U-Net V1' },
  { id: 'attention_unet_v1', label: 'Attention U-Net V1' },
  { id: 'res_attention_unet_v1', label: 'Residual Attention U-Net V1' },
  { id: 'unet_plus_plus_v1', label: 'U-Net++ V1' },
]

function App() {
  const [activePage, setActivePage] = useState<Page>('Imaging')
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [selectedModel, setSelectedModel] = useState('baseline_unet_v1')

  const activeModel = models.find(
    (model) => model.id === selectedModel
  )

  return (
    <div className="app">
      <main>
        {activePage === 'Imaging' && (
          <ImagingPage
            result={result}
            onResult={setResult}
            selectedModel={selectedModel}
            onModelChange={setSelectedModel}
          />
        )}

        {activePage === 'Models' && (
          <div className="app-page">
            <h1>Segmentation Models</h1>
            <p>Available models for thyroid ultrasound analysis.</p>

            <div className="models-list">
              {models.map((model) => (
                <div
  className={
    model.id === selectedModel
      ? 'model-card selected'
      : 'model-card'
  }
  key={model.id}
>
                  <h3>{model.label}</h3>
                  <p>
                    {model.id === selectedModel
                      ? 'Currently selected for inference.'
                      : 'Available for selection in Imaging.'}
                  </p>
                  <span>
                    {model.id === selectedModel
                      ? 'Active selection'
                      : 'Available'}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {activePage === 'Results' && (
          <ResultsPage result={result} />
        )}

        {activePage === 'System' && (
  <div className="app-page system-page">
    <h1>System Overview</h1>
    <p className="system-subtitle">
      ThyroVision AI · Technical information and evaluation environment
    </p>

    <div className="system-grid">
      <div className="system-card">
        <span>BACKEND API</span>
        <strong>127.0.0.1:8000</strong>
        <small>Configured endpoint</small>
      </div>

      <div className="system-card">
        <span>SELECTED MODEL</span>
        <strong>{activeModel?.label ?? selectedModel}</strong>
        <small>Model selected for inference</small>
      </div>

      <div className="system-card">
        <span>AVAILABLE MODELS</span>
        <strong>4 Architectures</strong>
        <small>U-Net · Attention U-Net · Residual Attention U-Net · U-Net++</small>
      </div>

      <div className="system-card">
        <span>EVALUATION DATASET</span>
        <strong>TN3K</strong>
        <small>614 test images</small>
      </div>

      <div className="system-card">
        <span>BENCHMARK DEVICE</span>
        <strong>CPU</strong>
        <small>CUDA unavailable during evaluation</small>
      </div>

      <div className="system-card">
        <span>PROJECT MODE</span>
        <strong>Research Prototype</strong>
        <small>Experimental thyroid ultrasound segmentation</small>
      </div>
    </div>

    <div className="system-note">
      <strong>Research Notice</strong>
      <p>
        This project is a research prototype and is not intended
        to replace professional medical diagnosis.
      </p>
    </div>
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
