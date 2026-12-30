




import { useState } from 'react'
import type { ChangeEvent } from 'react'

import ImageViewer from '../components/ImageViewer'
import MetricsPanel from '../components/MetricsPanel'
import ModelSelector from '../components/ModelSelector'

import { predictImage } from '../services/api'
import type { PredictionResponse } from '../services/api'

import type { AnalysisMetrics, ViewMode } from '../types/prediction'

type ImagingPageProps = {
  result: PredictionResponse | null
  onResult: (result: PredictionResponse | null) => void
  selectedModel: string
  onModelChange: (model: string) => void
  onOriginalImageChange: (url: string | null) => void
}

function ImagingPage({
  result,
  onResult,
  selectedModel,
  onModelChange,
  onOriginalImageChange,
}: ImagingPageProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)

  const [viewMode, setViewMode] = useState<ViewMode>('source')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]

    if (!file) return

    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image.')
      return
    }

    // Release the previous preview URL
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }

    // Create one URL for the selected image
    const imageUrl = URL.createObjectURL(file)

    setSelectedFile(file)
    setPreviewUrl(imageUrl)

    // Share the original image URL with App.tsx
    onOriginalImageChange(imageUrl)
console.log('IMAGE URL SENT:', imageUrl)
    // Reset previous analysis
    onResult(null)
    setError('')
    setViewMode('source')
  }

  const handleAnalyze = async () => {
    if (!selectedFile || loading) return

    setLoading(true)
    setError('')
    onResult(null)

    try {
      const data = await predictImage(selectedFile, selectedModel)

      onResult(data)
      setViewMode('fusion')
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
    <div className="imaging-page">
      <header className="imaging-heading">
        <div>
          <p className="eyebrow">THYROVISION AI / WORKSPACE</p>
          <h1>Medical Imaging Analysis</h1>
          <p>
            Upload thyroid ultrasound images and analyze them
            using AI segmentation models.
          </p>
        </div>

        <span className="research-badge">Research Prototype</span>
      </header>

      <div className="imaging-workspace">
        <div className="imaging-main-column">

          {/* Upload and image preview */}
          <div className="image-input-row">

            <section className="workspace-card upload-card">
              <div className="section-heading">
                <div>
                  <h2>Upload Image</h2>
                  <p>Select an ultrasound image from your device.</p>
                </div>

                <span className="section-number">01</span>
              </div>

              <label className="upload-area">
                <span className="upload-icon">＋</span>
                <strong>Choose an image</strong>
                <span>Click here to browse your files</span>
                <span className="upload-format">
                  Supported: image files
                </span>

                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={handleFileChange}
                />
              </label>
            </section>

            <section className="workspace-card selected-image-card">
              <div className="section-heading">
                <div>
                  <h2>Selected Image</h2>
                  <p>
                    {selectedFile
                      ? selectedFile.name
                      : 'Your selected image will appear here.'}
                  </p>
                </div>

                <span className="section-number">02</span>
              </div>

              <ImageViewer
                imageUrl={previewUrl}
                maskUrl={maskUrl}
                overlayUrl={overlayUrl}
                mode={viewMode}
              />

              {result && (
                <div className="image-view-controls">
                  <button
                    className={
                      viewMode === 'source'
                        ? 'image-mode active'
                        : 'image-mode'
                    }
                    onClick={() => setViewMode('source')}
                  >
                    Original
                  </button>

                  <button
                    className={
                      viewMode === 'mask'
                        ? 'image-mode active'
                        : 'image-mode'
                    }
                    onClick={() => setViewMode('mask')}
                    disabled={!maskUrl}
                  >
                    Mask
                  </button>

                  <button
                    className={
                      viewMode === 'fusion'
                        ? 'image-mode active'
                        : 'image-mode'
                    }
                    onClick={() => setViewMode('fusion')}
                    disabled={!overlayUrl}
                  >
                    Overlay
                  </button>
                </div>
              )}
            </section>

          </div>

          {/* Model selection and analysis */}
          <section className="workspace-card model-selection-card">
            <div className="section-heading">
              <div>
                <h2>Model Selection</h2>
                <p>Choose the segmentation architecture.</p>
              </div>

              <span className="section-number">03</span>
            </div>

            <div className="model-action-row">
              <ModelSelector
                selectedModel={selectedModel}
                onModelChange={onModelChange}
              />

              <button
                className="analyze-button"
                onClick={handleAnalyze}
                disabled={!selectedFile || loading}
              >
                {loading ? 'Analyzing...' : 'Analyze Image'}
              </button>
            </div>

            {!selectedFile && (
              <p className="action-hint">
                Upload an image before starting the analysis.
              </p>
            )}
          </section>

          {/* Analysis status */}
          <section className="workspace-card analysis-status-card">
            <div className="section-heading">
              <div>
                <h2>Analysis Status</h2>

                <p>
                  {loading
                    ? 'The model is processing your image.'
                    : error
                      ? 'The analysis could not be completed.'
                      : result
                        ? 'Analysis completed successfully.'
                        : 'Waiting for an image analysis.'}
                </p>
              </div>

              <span
                className={`analysis-status ${
                  loading
                    ? 'loading'
                    : result
                      ? 'success'
                      : error
                        ? 'error'
                        : ''
                }`}
              >
                {loading
                  ? 'Processing'
                  : result
                    ? 'Completed'
                    : error
                      ? 'Error'
                      : 'Idle'}
              </span>
            </div>

            {error && <p className="analysis-error">{error}</p>}
          </section>
        </div>

        {/* Right summary column */}
        <aside className="imaging-summary-column">
          <section className="workspace-card summary-card">
            <div className="section-heading">
              <div>
                <h2>Analysis Summary</h2>
                <p>Measurements from the backend response.</p>
              </div>
            </div>

            <MetricsPanel metrics={metrics} />

            {result && (
              <>
                <div className="summary-detail">
                  <span>Nodule Count</span>
                  <strong>{result.analysis.nodule_count}</strong>
                </div>

                <div className="summary-detail">
                  <span>Segmentation Model</span>
                  <strong>{result.analysis.models.segmentation}</strong>
                </div>
              </>
            )}

            {!result && (
              <p className="summary-empty">
                Analysis measurements will appear here after
                successful inference.
              </p>
            )}
          </section>

          {/* Selected file information */}
          <section className="workspace-card file-information-card">
            <h2>Image Information</h2>

            <div className="summary-detail">
              <span>File Status</span>
              <strong>
                {selectedFile ? 'Image loaded' : 'No image selected'}
              </strong>
            </div>

            {selectedFile && (
              <>
                <div className="summary-detail">
                  <span>File Name</span>
                  <strong>{selectedFile.name}</strong>
                </div>

                <div className="summary-detail">
                  <span>File Size</span>
                  <strong>
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                  </strong>
                </div>
              </>
            )}
          </section>

          <p className="medical-notice">
            Research prototype only. Not intended to replace
            professional medical diagnosis.
          </p>
        </aside>
      </div>
    </div>
  )
}

export default ImagingPage
