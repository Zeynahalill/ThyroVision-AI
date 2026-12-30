


import { useEffect, useState } from 'react'
import ResearchPage from './pages/ResearchPage'
import ImagingPage from './pages/ImagingPage'
import ModelsPage from './pages/ModelsPage'
import ResultsPage from './pages/ResultsPage'
import SystemPage from './pages/SystemPage'

import type { PredictionResponse } from './services/api'

import './App.css'

type Page = 'Imaging' | 'Models' | 'Results' | 'System' | 'Research'

const models = [
  { id: 'baseline_unet_v1', label: 'Baseline U-Net V1' },
  { id: 'attention_unet_v1', label: 'Attention U-Net V1' },
  { id: 'res_attention_unet_v1', label: 'Residual Attention U-Net V1' },
  { id: 'unet_plus_plus_v1', label: 'U-Net++ V1' },
]

const navigation = [
  { page: 'Imaging' as Page, icon: '▧', label: 'Imaging' },
  { page: 'Results' as Page, icon: '▥', label: 'Results' },
  { page: 'Models' as Page, icon: '▱', label: 'Models' },
  { page: 'System' as Page, icon: '⌘', label: 'System Overview' },
  { page: 'Research' as Page, icon: '⌁', label: 'Research Dashboard' },
]

function App() {
  const [activePage, setActivePage] = useState<Page>('Imaging')
  const [voiceTab, setVoiceTab] = useState<
  'layers' | 'training' | 'comparison' | 'xai' | 'tensorboard' | null
>(null)
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [originalImageUrl, setOriginalImageUrl] = useState<string | null>(null)
  const [selectedModel, setSelectedModel] = useState('baseline_unet_v1')
useEffect(() => {
  const checkVoiceCommands = async () => {
    try {
      const response = await fetch(
        'http://127.0.0.1:8000/voice/command/next'
      )

      if (!response.ok) return

      const data = await response.json()

      if (!data.command) return

      const commandMap = {
        layer_explorer: 'layers',
        training_monitor: 'training',
        model_comparison: 'comparison',
        xai_explorer: 'xai',
        tensorboard: 'tensorboard',
      } as const

      const targetTab =
        commandMap[data.command as keyof typeof commandMap]

      if (targetTab) {
        setVoiceTab(targetTab)
        setActivePage('Research')
      }
    } catch (error) {
      // Backend may be temporarily unavailable.
    }
  }

  const interval = window.setInterval(
    checkVoiceCommands,
    700
  )

  return () => window.clearInterval(interval)
}, [])
  // Debug: check whether the original image URL reaches App
  console.log('IMAGE URL IN APP:', originalImageUrl)

  const activeModel = models.find(
    (model) => model.id === selectedModel
  )

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">✚</div>

          <div className="brand-name">
            ThyroVision <span>AI</span>
          </div>

          <div className="brand-divider" />

          <p>Intelligent Thyroid Ultrasound Analysis</p>
        </div>

        <div className="topbar-actions">
          <span className="research-badge">
            Research Prototype
          </span>

          <span className="system-status">
            <span className="online-dot" />
            System Interface
          </span>
        </div>
      </header>

      <div className="app-body">
        <aside className="sidebar">
          <nav className="sidebar-nav">
            {navigation.map((item) => (
              <button
                key={item.page}
                className={
                  activePage === item.page
                    ? 'sidebar-link active'
                    : 'sidebar-link'
                }
                onClick={() => setActivePage(item.page)}
              >
                <span className="sidebar-icon">{item.icon}</span>
                <span>{item.label}</span>
              </button>
            ))}
          </nav>

          <div className="sidebar-visual" aria-hidden="true">
            <div className="thyroid-orbit">

<svg viewBox="0 0 240 240" className="thyroid-svg">
  <defs>
    <radialGradient id="holoGlow">
      <stop offset="0%" stopColor="#8cf4ff" stopOpacity=".3" />
      <stop offset="65%" stopColor="#38bfff" stopOpacity=".12" />
      <stop offset="100%" stopColor="#38bfff" stopOpacity="0" />
    </radialGradient>

    <linearGradient id="holoThyroid" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stopColor="#e3ffff" />
      <stop offset="35%" stopColor="#69e5ff" />
      <stop offset="70%" stopColor="#27aefa" />
      <stop offset="100%" stopColor="#c5ffff" />
    </linearGradient>

    <linearGradient id="holoRing" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stopColor="#e2ffff" />
      <stop offset="50%" stopColor="#32c8ff" />
      <stop offset="100%" stopColor="#7eacff" />
    </linearGradient>

    <filter id="holoBlur">
      <feGaussianBlur stdDeviation="4" />
    </filter>

    <filter id="holoGlowEffect">
      <feGaussianBlur stdDeviation="1.8" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>

    <pattern id="holoGrid" width="10" height="10" patternUnits="userSpaceOnUse">
      <path d="M10 0H0V10" fill="none" stroke="#a4f3ff" strokeWidth=".5" opacity=".45" />
    </pattern>

    <clipPath id="thyroidClip">
      <path d="M115 105 C106 79 94 53 78 51 C62 49 52 67 54 91 C56 117 68 145 88 151 C103 156 113 143 116 126 C117 118 117 111 115 105Z" />
      <path d="M125 105 C134 79 146 53 162 51 C178 49 188 67 186 91 C184 117 172 145 152 151 C137 156 127 143 124 126 C123 118 123 111 125 105Z" />
    </clipPath>
  </defs>

  {/* Background glow */}
  <circle cx="120" cy="112" r="100" fill="url(#holoGlow)" />

  {/* Outer technical rings */}
  <circle cx="120" cy="112" r="91" fill="none" stroke="#8cecff" strokeWidth="1" opacity=".35" />
  <circle cx="120" cy="112" r="83" fill="none" stroke="#53d8ff" strokeWidth="1" strokeDasharray="3 5" opacity=".6" />
  <circle cx="120" cy="112" r="72" fill="none" stroke="#b5f7ff" strokeWidth="1" opacity=".35" />

  <circle
    cx="120"
    cy="112"
    r="82"
    fill="none"
    stroke="url(#holoRing)"
    strokeWidth="3"
    strokeDasharray="48 13 19 12 35 15"
    filter="url(#holoGlowEffect)"
    opacity=".85"
  />

  <circle
    cx="120"
    cy="112"
    r="64"
    fill="none"
    stroke="#73eaff"
    strokeWidth="1"
    strokeDasharray="2 5"
    opacity=".65"
  />

  {/* Corner scanning brackets */}
  <g fill="none" stroke="#d8ffff" strokeWidth="2" opacity=".85">
    <path d="M30 57V30H57" />
    <path d="M183 30H210V57" />
    <path d="M30 167V194H57" />
    <path d="M183 194H210V167" />
  </g>

  {/* Light behind thyroid */}
  <ellipse cx="120" cy="111" rx="62" ry="58" fill="#46cfff" opacity=".13" filter="url(#holoBlur)" />

  {/* Thyroid outline glow */}
  <path
    d="M115 105 C106 79 94 53 78 51 C62 49 52 67 54 91 C56 117 68 145 88 151 C103 156 113 143 116 126 C117 118 117 111 115 105Z
       M125 105 C134 79 146 53 162 51 C178 49 188 67 186 91 C184 117 172 145 152 151 C137 156 127 143 124 126 C123 118 123 111 125 105Z"
    fill="#46cfff"
    fillOpacity=".16"
    stroke="#a8f8ff"
    strokeWidth="5"
    filter="url(#holoBlur)"
  />

  {/* Thyroid lobes */}
  <path
    d="M115 105 C106 79 94 53 78 51 C62 49 52 67 54 91 C56 117 68 145 88 151 C103 156 113 143 116 126 C117 118 117 111 115 105Z"
    fill="url(#holoThyroid)"
    fillOpacity=".48"
    stroke="#e2ffff"
    strokeWidth="2.4"
    filter="url(#holoGlowEffect)"
  />

  <path
    d="M125 105 C134 79 146 53 162 51 C178 49 188 67 186 91 C184 117 172 145 152 151 C137 156 127 143 124 126 C123 118 123 111 125 105Z"
    fill="url(#holoThyroid)"
    fillOpacity=".48"
    stroke="#e2ffff"
    strokeWidth="2.4"
    filter="url(#holoGlowEffect)"
  />

  {/* Digital mesh inside thyroid */}
  <g clipPath="url(#thyroidClip)" opacity=".9">
    <rect x="48" y="45" width="145" height="115" fill="url(#holoGrid)" />

    <g stroke="#d4ffff" strokeWidth=".8" opacity=".85" fill="none">
      <path d="M55 72L83 58L108 80L120 111L95 139L65 115L55 72Z" />
      <path d="M83 58L82 94L108 80L95 139" />
      <path d="M55 95L82 94L108 115L120 111" />
      <path d="M65 115L82 94L95 139" />
      <path d="M185 72L157 58L132 80L120 111L145 139L175 115L185 72Z" />
      <path d="M157 58L158 94L132 80L145 139" />
      <path d="M185 95L158 94L132 115L120 111" />
      <path d="M175 115L158 94L145 139" />
    </g>

    <g fill="#f1ffff">
      <circle cx="83" cy="58" r="2" />
      <circle cx="108" cy="80" r="2" />
      <circle cx="82" cy="94" r="2" />
      <circle cx="95" cy="139" r="2" />
      <circle cx="157" cy="58" r="2" />
      <circle cx="132" cy="80" r="2" />
      <circle cx="158" cy="94" r="2" />
      <circle cx="145" cy="139" r="2" />
    </g>
  </g>

  {/* Central isthmus */}
  <path
    d="M114 104 C117 112 117 126 120 132 C123 126 123 112 126 104"
    fill="none"
    stroke="#e2ffff"
    strokeWidth="4"
    strokeLinecap="round"
    filter="url(#holoGlowEffect)"
  />

  {/* Scanning marks */}
  <g fill="none" stroke="#8df1ff" strokeWidth="1.2" opacity=".8">
    <path d="M120 18V28M120 196V206M25 112H35M205 112H215" />
    <path d="M49 48L55 54M185 170L191 176M49 176L55 170M185 54L191 48" />
  </g>

  {/* Small data points */}
  <g fill="#e3ffff" filter="url(#holoGlowEffect)">
    <circle cx="42" cy="112" r="2" />
    <circle cx="198" cy="112" r="2" />
    <circle cx="120" cy="30" r="2" />
    <circle cx="120" cy="194" r="2" />
  </g>
</svg>

            </div>
          </div>

          <div className="sidebar-brand">
            <div className="sidebar-medical-icon">✚</div>

            <strong>
              ThyroVision <span>AI</span>
            </strong>

            <p>
              Thyroid Imaging · Segmentation · AI Analysis
            </p>
          </div>
        </aside>

        <main className="page-content">
          {activePage === 'Imaging' && (
            <ImagingPage
              result={result}
              onResult={setResult}
              selectedModel={selectedModel}
              onModelChange={setSelectedModel}
              onOriginalImageChange={setOriginalImageUrl}
            />
          )}

          {activePage === 'Models' && <ModelsPage />}

          {activePage === 'Results' && (
            <ResultsPage
              result={result}
              originalImageUrl={originalImageUrl}
            />
          )}

          {activePage === 'System' && (
            <SystemPage
              selectedModel={activeModel?.label ?? selectedModel}
            />
          )}
         {activePage === 'Research' && (
  <ResearchPage voiceTab={voiceTab} />
)}
        </main>
      </div>

      <footer className="app-footer">
        THYROVISION AI · RESEARCH PROTOTYPE
      </footer>
    </div>
  )
}

export default App
