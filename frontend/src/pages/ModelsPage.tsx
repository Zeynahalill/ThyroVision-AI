import { useState } from 'react'

type MetricKey = 'dice' | 'iou' | 'time' | 'fps' | 'params'

const models = [
  {
    id: 'baseline_unet_v1',
    name: 'Baseline U-Net',
    description:
      'The standard U-Net architecture with an encoder-decoder structure and skip connections for thyroid ultrasound segmentation.',
    dice: 0.817312,
    iou: 0.728594,
    time: 117.22,
    fps: 8.53,
    params: '7.76 M',
    badge: 'Best Speed',
    diagram: 'unet',
  },
  {
    id: 'attention_unet_v1',
    name: 'Attention U-Net',
    description:
      'Uses attention gates to focus on relevant image regions and improve feature selection during segmentation.',
    dice: 0.806690,
    iou: 0.716068,
    time: 125.64,
    fps: 7.96,
    params: '7.85 M',
    badge: '',
    diagram: 'attention',
  },
  {
    id: 'res_attention_unet_v1',
    name: 'Residual Attention U-Net',
    description:
      'Combines residual learning and attention mechanisms to improve feature extraction and segmentation robustness.',
    dice: 0.807916,
    iou: 0.715984,
    time: 163.78,
    fps: 6.11,
    params: '8.20 M',
    badge: 'Fewest Zero-Dice',
    diagram: 'residual',
  },
  {
    id: 'unet_plus_plus_v1',
    name: 'U-Net++',
    description:
      'Uses nested and dense skip connections to enhance multi-scale feature fusion for image segmentation.',
    dice: 0.823616,
    iou: 0.731499,
    time: 406.27,
    fps: 2.46,
    params: '9.16 M',
    badge: 'Best Accuracy',
    diagram: 'nested',
  },
]

const metricLabels: Record<MetricKey, string> = {
  dice: 'Dice Score',
  iou: 'IoU',
  fps: 'FPS',
  time: 'Inference Time',
  params: 'Parameters',
}

function ArchitectureDiagram({ type }: { type: string }) {
  return (
    <div className={`architecture-diagram diagram-${type}`}>
      <div className="diagram-encoder">
        <span />
        <span />
        <span />
        <span />
      </div>

      <div className="diagram-connections">
        <i />
        <i />
        <i />
        {type === 'attention' && <b>A</b>}
        {type === 'residual' && (
          <>
            <b>+</b>
            <b>A</b>
          </>
        )}
        {type === 'nested' && (
          <>
            <i />
            <i />
            <i />
          </>
        )}
      </div>

      <div className="diagram-decoder">
        <span />
        <span />
        <span />
        <span />
      </div>
    </div>
  )
}

function ModelsPage() {
  const [activeMetric, setActiveMetric] = useState<MetricKey>('dice')

  const bestDice = [...models].sort((a, b) => b.dice - a.dice)[0]
  const fastest = [...models].sort((a, b) => a.time - b.time)[0]
  const bestIou = [...models].sort((a, b) => b.iou - a.iou)[0]
  const fewestZeroDice = 11

  const getMetricValue = (model: (typeof models)[number]) => {
    if (activeMetric === 'time') return model.time
    if (activeMetric === 'fps') return model.fps
    if (activeMetric === 'params') return Number.parseFloat(model.params)
    return model[activeMetric]
  }

  const getBarWidth = (model: (typeof models)[number]) => {
    const values = models.map(getMetricValue)
    const max = Math.max(...values)


    if (activeMetric === 'time' || activeMetric === 'params') {
      return `${(getMetricValue(model) / max) * 100}%`
    }

    return `${(getMetricValue(model) / max) * 100}%`
  }

  const formatMetric = (model: (typeof models)[number]) => {
    switch (activeMetric) {
      case 'dice':
        return model.dice.toFixed(4)
      case 'iou':
        return model.iou.toFixed(4)
      case 'fps':
        return model.fps.toFixed(2)
      case 'time':
        return `${model.time.toFixed(2)} ms`
      case 'params':
        return model.params
    }
  }

  return (
    <div className="models-page">
      <header className="models-heading">
        <div>
          <p className="models-eyebrow">THYROVISION AI / MODEL CENTER</p>
          <h1>Segmentation Models</h1>
          <p>
            AI models for thyroid ultrasound segmentation and analysis.
          </p>
        </div>

        <span className="models-heading-badge">
          4 Models Available
        </span>
      </header>

      <section className="model-cards-grid">
        {models.map((model) => (
          <article className="model-info-card" key={model.id}>
            {model.badge && (
              <span
                className={`model-award ${
                  model.badge === 'Best Accuracy'
                    ? 'accuracy-award'
                    : model.badge === 'Best Speed'
                      ? 'speed-award'
                      : 'zero-award'
                }`}
              >
                {model.badge === 'Best Accuracy' && '♛'}
                {model.badge === 'Best Speed' && '↯'}
                {model.badge === 'Fewest Zero-Dice' && '✓'}
                {' '}{model.badge}
              </span>
            )}

            <div className="model-card-title">
              <span className="model-title-icon">◇</span>
              <h2>{model.name}</h2>
            </div>

            <ArchitectureDiagram type={model.diagram} />

            <p className="model-description">{model.description}</p>

            <div className="model-stat-list">
              <div className="model-stat">
                <span><b>◉</b> Dice Score</span>
                <strong>{model.dice.toFixed(4)}</strong>
              </div>

              <div className="model-stat">
                <span><b>▧</b> IoU</span>
                <strong>{model.iou.toFixed(4)}</strong>
              </div>

              <div className="model-stat">
                <span><b>◷</b> FPS</span>
                <strong>{model.fps.toFixed(2)}</strong>
              </div>

              <div className="model-stat">
                <span><b>◷</b> Inference Time</span>
                <strong>{model.time.toFixed(2)} ms</strong>
              </div>

              <div className="model-stat">
                <span><b>♧</b> Parameters</span>
                <strong>{model.params}</strong>
              </div>
            </div>
          </article>
        ))}
      </section>

      <section className="models-lower-grid">
        <article className="model-comparison-card">
          <div className="comparison-heading">
            <div>
              <span className="comparison-icon">▥</span>
              <div>
                <h2>Model Comparison</h2>
                <p>Compare evaluation metrics across all models.</p>
              </div>
            </div>
          </div>

          <div className="metric-tabs">
            {(Object.keys(metricLabels) as MetricKey[]).map((key) => (
              <button
                key={key}
                className={activeMetric === key ? 'active' : ''}
                onClick={() => setActiveMetric(key)}
              >
                {metricLabels[key]}
              </button>
            ))}
          </div>

          <div className="comparison-chart">
            {models.map((model) => (
              <div className="comparison-row" key={model.id}>
                <span className="comparison-model-name">
                  {model.name}
                </span>

                <div className="comparison-track">
                  <div
                    className={`comparison-bar ${
                      model.id === bestDice.id ? 'best-bar' : ''
                    }`}
                    style={{ width: getBarWidth(model) }}
                  />
                </div>

                <strong className="comparison-value">
                  {formatMetric(model)}
                </strong>
              </div>
            ))}
          </div>

          <p className="chart-footnote">
            Evaluation results on the TN3K test set (614 images).
          </p>
        </article>

        <aside className="model-insights-card">
          <div className="insights-heading">
            <span>◎</span>
            <h2>Summary & Insights</h2>
          </div>

          <div className="insight-item">
            <span className="insight-icon gold">♛</span>
            <div>
              <strong>Best Accuracy: {bestDice.name}</strong>
              <p>
                Highest Dice Score ({bestDice.dice.toFixed(4)})
                and IoU ({bestIou.iou.toFixed(4)}) in the evaluation.
              </p>
            </div>
          </div>

          <div className="insight-item">
            <span className="insight-icon blue">↯</span>
            <div>
              <strong>Best Speed: {fastest.name}</strong>
              <p>
                Fastest inference ({fastest.time.toFixed(2)} ms)
                and highest throughput ({fastest.fps.toFixed(2)} FPS).
              </p>
            </div>
          </div>

          <div className="insight-item">
            <span className="insight-icon green">✓</span>
            <div>
              <strong>Fewest Zero-Dice Cases</strong>
              <p>
                Residual Attention U-Net recorded {fewestZeroDice}
                zero-Dice cases in the test evaluation.
              </p>
            </div>
          </div>

          <div className="insight-item">
            <span className="insight-icon purple">⚖</span>
            <div>
              <strong>Performance Trade-off</strong>
              <p>
                U-Net++ achieved the highest segmentation scores,
                while Baseline U-Net provided the fastest inference.
              </p>
            </div>
          </div>
        </aside>
      </section>

      <p className="models-disclaimer">
        Research evaluation results only. Model performance does not
        represent a clinical diagnosis or guarantee.
      </p>
    </div>
  )
}

export default ModelsPage
