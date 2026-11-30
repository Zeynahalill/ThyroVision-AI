
import { useState } from 'react'
import type { ChangeEvent } from 'react'

import ViewModeSelector from '../components/ViewModeSelector'
import ImageViewer from '../components/ImageViewer'
import MetricsPanel from '../components/MetricsPanel'
import ModelSelector from '../components/ModelSelector'

import { predictImage } from '../services/api'

import type {
  ViewMode,
  AnalysisMetrics,
} from '../types/prediction'

import type { PredictionResponse } from '../services/api'

function ImagingPage({
  result,
  onResult,
  selectedModel,
  onModelChange,
}: {
  result: PredictionResponse | null
  onResult: (result: PredictionResponse | null) => void
  selectedModel: string
  onModelChange: (model: string) => void
}) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)

  const [viewMode, setViewMode] = useState<ViewMode>('fusion')


  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')


  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]

    if (!file) return

    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image.')
      return
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }

    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
   onResult(null)
    setError('')
    setViewMode('source')
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return

    setLoading(true)
    setError('')
  onResult(null)

    try {
      const data = await predictImage(selectedFile, selectedModel)
   onResult(data)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not connect to the backend.'
      )
    } finally {
      setLoading(false)
    }
  }

  const maskUrl = result?.mask_base64
    ? `data:image/png;base64,${result.mask_base64}`
    : null
    const overlayUrl = result?.overlay_base64
  ? `data:image/png;base64,${result.overlay_base64}`
  : null

  const firstNodule = result?.analysis.nodules?.[0]

const metrics: AnalysisMetrics | null = result
  ? {
      mask_area: firstNodule?.area,
      diameter: firstNodule?.equivalent_diameter,
      resolution: `${result.analysis.image_size.width} × ${result.analysis.image_size.height}`,
      unit: firstNodule?.unit ?? 'px',
    }
  : null

  return (
    <main className="imaging-page">
      <header className="page-heading">
        <div>
          <p className="eyebrow">AI-POWERED MEDICAL IMAGING</p>
          <h1>Thyroid Ultrasound Analysis</h1>
          <p>Upload and analyze thyroid ultrasound images.</p>
        </div>

        <span className="system-badge">
          <span className="status-dot"></span>
          Research Mode
        </span>
      </header>

      <section className="imaging-toolbar">
        <div>
          <h2>Imaging Workspace</h2>
          <p>Source image and segmentation visualization</p>
        </div>

        <div className="toolbar-actions">
          <label className="import-button">
            Import Image
            <input
              type="file"
              accept="image/*"
              hidden
              onChange={handleFileChange}
            />
          </label>

          <button
            className="analyze-button"
            onClick={handleAnalyze}
            disabled={!selectedFile || loading}
          >
            {loading ? 'Analyzing...' : 'Analyze Image'}
          </button>
        </div>
      </section>

      <section className="imaging-layout">
        <div className="viewer-card">
          <div className="viewer-toolbar">
            <div>
              <h3>Image Viewer</h3>
              <p>
                {selectedFile ? selectedFile.name : 'No image loaded'}
              </p>
            </div>

            <ViewModeSelector
              activeMode={viewMode}
              onModeChange={setViewMode}
            />
          </div>

         <ImageViewer
  imageUrl={previewUrl}
  maskUrl={maskUrl}
  overlayUrl={overlayUrl}
  mode={viewMode}
/>
        </div>

        <aside className="insights-sidebar">
          <MetricsPanel metrics={metrics} />

          <ModelSelector
  selectedModel={selectedModel}
  onModelChange={onModelChange}
/>

          <div className="file-status">
            <span>Selected File</span>
            <strong>
              {selectedFile ? 'Image loaded' : 'Waiting for image'}
            </strong>
          </div>
        </aside>
      </section>

      {error && (
        <div className="error-message">
          <strong>Analysis unavailable</strong>
          <p>{error}</p>
        </div>
      )}



    </main>
  )
}

export default ImagingPage
