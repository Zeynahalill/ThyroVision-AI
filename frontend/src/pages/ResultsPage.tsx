




import { useState } from 'react'
import type { PredictionResponse } from '../services/api'

type ResultsPageProps = {
  result: PredictionResponse | null
  originalImageUrl: string | null
}

type ResultTab = 'comparison' | 'measurement' | 'findings'
type ImageMode = 'side' | 'overlay' | 'swipe'

function formatNumber(
  value: number | null | undefined,
  digits = 2
) {
  return typeof value === 'number' ? value.toFixed(digits) : '—'
}

function formatConfidence(value: number | null | undefined) {
  if (typeof value !== 'number') return '—'
  const percentage = value <= 1 ? value * 100 : value
  return `${percentage.toFixed(1)}%`
}

function ResultsPage({ result, originalImageUrl }: ResultsPageProps) {
  const [activeTab, setActiveTab] = useState<ResultTab>('comparison')
  const [imageMode, setImageMode] = useState<ImageMode>('side')

  if (!result) {
    return (
      <div className="results-page-v2">
        <header className="results-title-row">
          <div>
            <p className="results-eyebrow">AI ANALYSIS OUTPUT</p>
            <h1>Results</h1>
            <p>
              AI analysis results, segmentation outputs, measurements and clinical summary
            </p>
          </div>
        </header>

        <section className="results-empty-v2">
          <div className="results-empty-symbol">▧</div>
          <h2>No analysis available</h2>
          <p>Please upload an ultrasound image and run the analysis first.</p>
        </section>
      </div>
    )
  }

  const analysis = result.analysis
  const nodules = analysis.nodules ?? []
  const nodule = nodules[0]

  const totalArea = nodules.reduce(
    (sum, item) => sum + (item.area ?? 0),
    0
  )

  const widths = nodules
    .map(item => item.width ?? item.long_axis)
    .filter((value): value is number => typeof value === 'number')

  const heights = nodules
    .map(item => item.height ?? item.short_axis)
    .filter((value): value is number => typeof value === 'number')

  const width = widths.length ? Math.max(...widths) : undefined
  const height = heights.length ? Math.max(...heights) : undefined
  const confidence = nodule?.detection_confidence

  const maskUrl = result.mask_base64
    ? `data:image/png;base64,${result.mask_base64}`
    : null

  const overlayUrl = result.overlay_base64
    ? `data:image/png;base64,${result.overlay_base64}`
    : null

  const unit = nodule?.unit ?? 'px'

  const measurements = [
  { label: 'Nodule Count', value: analysis.nodule_count },
  {
    label: 'Area',
    value: `${formatNumber(totalArea)} ${nodule?.unit ?? 'px²'}`,
  },
  { label: 'Width', value: nodule ? `${formatNumber(width)} ${unit}` : '—' },
  { label: 'Height', value: nodule ? `${formatNumber(height)} ${unit}` : '—' },
  {
    label: 'Equivalent Diameter',
    value: nodule ? `${formatNumber(nodule.equivalent_diameter)} ${unit}` : '—',
  },
  { label: 'Confidence', value: formatConfidence(confidence) },
  { label: 'Model Used', value: analysis.models.segmentation },
]
  const maxDimension =
    typeof width === 'number' && typeof height === 'number'
      ? Math.max(width, height)
      : 0

  const widthPercentage =
    maxDimension > 0 && typeof width === 'number'
      ? (width / maxDimension) * 100
      : 0

  const heightPercentage =
    maxDimension > 0 && typeof height === 'number'
      ? (height / maxDimension) * 100
      : 0

  return (
    <div className="results-page-v2">
      <header className="results-title-row">
        <div>
          <p className="results-eyebrow">AI ANALYSIS OUTPUT</p>
          <h1>Results</h1>
          <p>
            AI analysis results, segmentation outputs, measurements and clinical summary
          </p>
        </div>

        <span className="results-complete-v2">
          <i /> Analysis Complete
        </span>
      </header>

      <section className="results-info-strip">
        <div className="results-info-item">
          <span className="results-info-icon">▧</span>
          <div>
            <small>Image File</small>
            <strong>{result.filename}</strong>
          </div>
        </div>

        <div className="results-info-item">
          <span className="results-info-icon">◫</span>
          <div>
            <small>Image Resolution</small>
            <strong>
              {analysis.image_size.width} × {analysis.image_size.height}
            </strong>
          </div>
        </div>

        <div className="results-info-item">
          <span className="results-info-icon">◇</span>
          <div>
            <small>Segmentation Model</small>
            <strong>{analysis.models.segmentation}</strong>
          </div>
        </div>

        <div className="results-info-status">
          <span className="results-online-dot" />
          Analysis Complete
        </div>
      </section>

      <div className="results-content-grid">
        <main className="results-main-v2">
          <section className="results-toolbar">
            <div className="results-tabs">
              <button
                className={activeTab === 'comparison' ? 'active' : ''}
                onClick={() => setActiveTab('comparison')}
              >
                ▦ Comparison View
              </button>

              <button
                className={activeTab === 'measurement' ? 'active' : ''}
                onClick={() => setActiveTab('measurement')}
              >
                ◩ Measurement View
              </button>

              <button
                className={activeTab === 'findings' ? 'active' : ''}
                onClick={() => setActiveTab('findings')}
              >
                ▤ Findings View
              </button>
            </div>

            <div className="results-view-modes">
              <span>View Mode:</span>

              <button
                className={imageMode === 'side' ? 'active' : ''}
                onClick={() => setImageMode('side')}
              >
                ▦ Side-by-Side
              </button>

              <button
                className={imageMode === 'overlay' ? 'active' : ''}
                onClick={() => setImageMode('overlay')}
              >
                ◫ Split Overlay
              </button>

              <button
                className={imageMode === 'swipe' ? 'active' : ''}
                onClick={() => setImageMode('swipe')}
              >
                ↔ Swipe
              </button>
            </div>
          </section>

          {activeTab === 'comparison' && (
            <section className="results-image-card">
              <div className="results-image-grid-v2">
                <article className="result-image-panel-v2">
                  <h3>▧ Original Ultrasound</h3>
                  <div className="result-image-frame-v2">
                    {originalImageUrl ? (
                      <img src={originalImageUrl} alt="Original ultrasound" />
                    ) : (
                      <p>Original image is not available.</p>
                    )}
                  </div>
                </article>

                <article className="result-image-panel-v2">
                  <h3>▱ Segmentation Mask</h3>
                  <div className="result-image-frame-v2 mask-frame-v2">
                    {maskUrl ? (
                      <img src={maskUrl} alt="Segmentation mask" />
                    ) : (
                      <p>Mask is not available.</p>
                    )}
                  </div>
                </article>

                <article className="result-image-panel-v2">
                  <h3>▱ Overlay (Image + Mask)</h3>
                  <div className="result-image-frame-v2">
                    {overlayUrl ? (
                      <img
                        src={overlayUrl}
                        alt="Ultrasound segmentation overlay"
                      />
                    ) : (
                      <p>Overlay is not available.</p>
                    )}
                  </div>
                </article>
              </div>

              {imageMode !== 'side' && (
                <div className="results-mode-note">
                  {imageMode === 'overlay'
                    ? 'Overlay output is displayed in the third image panel.'
                    : 'Swipe comparison is not available yet. Use the three image panels to compare the outputs.'}
                </div>
              )}
            </section>
          )}

          {activeTab === 'measurement' && (
            <section className="results-panel-v2">
              <h2>Measurements & Results</h2>
              <p className="results-panel-subtitle">
                Measurements returned by the analysis backend.
              </p>

              <div className="results-measurement-list-v2">
                {measurements.map(item => (
                  <div
                    className="results-measurement-row-v2"
                    key={item.label}
                  >
                    <span>{item.label}</span>
                    <strong>{item.value}</strong>
                  </div>
                ))}
              </div>
            </section>
          )}

          {activeTab === 'findings' && (
            <section className="results-panel-v2">
              <h2>Analysis Findings</h2>
              <p className="results-panel-subtitle">
                Available segmentation information returned by the backend.
              </p>

              <div className="results-finding-item">
                <span>Nodule Count</span>
                <strong>{analysis.nodule_count}</strong>
              </div>

              <div className="results-finding-item">
                <span>Segmentation Model</span>
                <strong>{analysis.models.segmentation}</strong>
              </div>

              <div className="results-finding-item">
                <span>Image Resolution</span>
                <strong>
                  {analysis.image_size.width} × {analysis.image_size.height}
                </strong>
              </div>

              <div className="results-finding-item">
                <span>Detection Confidence</span>
                <strong>{formatConfidence(confidence)}</strong>
              </div>

              <p className="results-research-note">
                This view presents model output only. It does not provide a clinical diagnosis.
              </p>
            </section>
          )}

          <div className="results-lower-grid-v2">
            <section className="results-panel-v2">
              <div className="results-panel-heading">
                <div>
                  <h2>▤ Measurements & Results</h2>
                  <p>Segmentation measurements</p>
                </div>
              </div>

              <div className="results-measurement-list-v2">
                {measurements.map(item => (
                  <div
                    className="results-measurement-row-v2"
                    key={item.label}
                  >
                    <span>{item.label}</span>
                    <strong>{item.value}</strong>
                  </div>
                ))}
              </div>
            </section>

            <section className="results-panel-v2">
              <div className="results-panel-heading">
                <div>
                  <h2>▥ Analysis Widgets</h2>
                  <p>Additional model measurements</p>
                </div>
              </div>

              <div className="results-widget-grid-v2">
                <div className="results-widget-v2">
                  <span>Nodule Size</span>
                  <strong>{formatNumber(nodule?.area)}</strong>
                  <small>{unit}²</small>
                </div>

                <div className="results-widget-v2">
                  <span>Aspect Ratio</span>
                  <strong>{formatNumber(nodule?.aspect_ratio)}</strong>
                  <small>Width / Height</small>
                </div>

                <div className="results-widget-v2">
                  <span>Confidence</span>
                  <strong>{formatConfidence(confidence)}</strong>
                  <small>Model output</small>
                </div>
              </div>

              <div className="results-dimensions-v2">
                <h3>Nodule Dimensions</h3>

                <div className="results-dimension-row-v2">
                  <span>Width</span>
                  <div className="results-dimension-track">
                    <div style={{ width: `${widthPercentage}%` }} />
                  </div>
                  <strong>{formatNumber(width)} {unit}</strong>
                </div>

                <div className="results-dimension-row-v2">
                  <span>Height</span>
                  <div className="results-dimension-track">
                    <div style={{ width: `${heightPercentage}%` }} />
                  </div>
                  <strong>{formatNumber(height)} {unit}</strong>
                </div>
              </div>
            </section>
          </div>
        </main>

        <aside className="results-sidebar-v2">
          <section className="results-panel-v2 results-summary-v2">
            <div className="results-panel-heading">
              <div>
                <h2>▤ AI Analysis Summary</h2>
                <p>Backend analysis overview</p>
              </div>
            </div>

            <div className="results-summary-banner">
              <div className="results-summary-symbol">✚</div>
              <div>
                <strong>Thyroid Ultrasound Analysis</strong>
                <p>AI Segmentation Output</p>
              </div>
            </div>

            <div className="results-summary-list-v2">
              <div>
                <span>Nodule Count</span>
                <strong>{analysis.nodule_count}</strong>
              </div>

              <div>
                <span>Total Area</span>
                <strong>
                  {formatNumber(totalArea)} {nodule?.unit ?? 'px²'}
                </strong>
              </div>

              <div>
                <span>Max Width</span>
                <strong>{formatNumber(width)} {unit}</strong>
              </div>

              <div>
                <span>Max Height</span>
                <strong>{formatNumber(height)} {unit}</strong>
              </div>

              <div>
                <span>Confidence</span>
                <strong>{formatConfidence(confidence)}</strong>
              </div>

              <div>
                <span>Model Used</span>
                <strong>{analysis.models.segmentation}</strong>
              </div>
            </div>
          </section>

          <section className="results-panel-v2 results-clinical-note">
            <h2>▤ Research Note</h2>
            <p>
              The displayed measurements are generated by an experimental
              segmentation model. They are intended for research and evaluation
              and should not be interpreted as a medical diagnosis.
            </p>
          </section>
        </aside>
      </div>
    </div>
  )
}

export default ResultsPage
