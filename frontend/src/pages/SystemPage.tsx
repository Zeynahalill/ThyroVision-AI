
type SystemPageProps = {
  selectedModel: string
}

const models = [
  'Baseline U-Net',
  'Attention U-Net',
  'Residual Attention U-Net',
  'U-Net++',
]

function SystemPage({ selectedModel }: SystemPageProps) {
  const modules = [
    {
      icon: '⇧',
      title: 'Data I/O',
      description: 'Image upload, format validation and input preprocessing.',
      status: 'Available',
    },
    {
      icon: '✦',
      title: 'AI Inference',
      description: 'Model loading and thyroid nodule segmentation.',
      status: 'Integrated',
    },
    {
      icon: '▥',
      title: 'Analysis',
      description: 'Nodule measurements and quantitative analysis.',
      status: 'Integrated',
    },
    {
      icon: '▧',
      title: 'Visualization',
      description: 'Original image, segmentation mask and overlay.',
      status: 'Available',
    },
    {
      icon: '</>',
      title: 'API Service',
      description: 'FastAPI endpoints and prediction response.',
      status: 'Integrated',
    },
  ]

  const systemDetails = [
    { label: 'Framework', value: 'FastAPI' },
    { label: 'API Endpoint', value: '127.0.0.1:8000/predict' },
    { label: 'Frontend', value: 'React + TypeScript' },
    { label: 'Backend', value: 'Python' },
    { label: 'Task', value: 'Image Segmentation' },
  ]

  return (
    <div className="system-dashboard">

      <header className="system-page-heading">
        <div>
          <span className="system-eyebrow">
            THYROVISION AI / SYSTEM CENTER
          </span>
          <h1>System Overview</h1>
          <p>
            System architecture, model configuration, dataset and project information.
          </p>
        </div>
        <span className="system-version">Research Prototype</span>
      </header>

      <section className="system-warning">
        <span className="warning-icon">⚠</span>
        <strong>Research Prototype</strong>
        <span>
          This system is intended for research and evaluation only,
          and is not approved for routine clinical use.
        </span>
      </section>

      <section className="system-panel architecture-panel">
        <div className="system-panel-heading">
          <div>
            <span className="system-panel-icon">▱</span>
            <div>
              <h2>System Architecture</h2>
              <p>End-to-end AI pipeline for thyroid ultrasound analysis</p>
            </div>
          </div>
          <span className="architecture-label">Processing Pipeline</span>
        </div>

        <div className="architecture-flow">
          <div className="architecture-step">
            <span className="architecture-icon">⇧</span>
            <strong>Image Upload</strong>
            <p>Thyroid ultrasound image</p>
            <small>Image input</small>
          </div>

          <span className="architecture-arrow">➜</span>

          <div className="architecture-step">
            <span className="architecture-icon">ϟ</span>
            <strong>FastAPI</strong>
            <p>Backend API</p>
            <small>Inference orchestration</small>
          </div>

          <span className="architecture-arrow">➜</span>

          <div className="architecture-step architecture-highlight">
            <span className="architecture-icon">◇</span>
            <strong>AI Model</strong>
            <p>{selectedModel}</p>
            <small>Selected segmentation model</small>
          </div>

          <span className="architecture-arrow">➜</span>

          <div className="architecture-step">
            <span className="architecture-icon">⌗</span>
            <strong>Image Analysis</strong>
            <p>Segmentation and measurements</p>
            <small>Quantitative analysis</small>
          </div>

          <span className="architecture-arrow">➜</span>

          <div className="architecture-step">
            <span className="architecture-icon">▧</span>
            <strong>Results</strong>
            <p>Mask and overlay</p>
            <small>Results visualization</small>
          </div>
        </div>
      </section>

      <section className="system-information-grid">

        <article className="system-panel backend-panel">
          <div className="system-panel-heading">
            <div>
              <span className="system-panel-icon">▣</span>
              <h2>Backend API</h2>
            </div>
            <span className="system-small-badge">FastAPI</span>
          </div>

          {systemDetails.map((item) => (
            <div className="system-info-row" key={item.label}>
              <span>{item.label}</span>
              <strong>{item.value}</strong>
            </div>
          ))}
        </article>

        <article className="system-panel selected-model-panel">
          <div className="system-panel-heading">
            <div>
              <span className="system-panel-icon">◇</span>
              <h2>Selected Model</h2>
            </div>
          </div>

          <div className="selected-model-display">
            <span className="selected-model-symbol">✦</span>
            <strong>{selectedModel}</strong>
            <small>Currently selected for inference</small>
          </div>

          <div className="system-info-row">
            <span>Architecture</span>
            <strong>U-Net family</strong>
          </div>
          <div className="system-info-row">
            <span>Task</span>
            <strong>Segmentation</strong>
          </div>
        </article>

        <article className="system-panel supported-models-panel">
          <div className="system-panel-heading">
            <div>
              <span className="system-panel-icon">▱</span>
              <h2>Supported Models</h2>
            </div>
            <span className="system-small-badge">4 Models</span>
          </div>

          {models.map((model) => (
            <div className="supported-model-row" key={model}>
              <span className="model-check">
                {model === selectedModel ? '●' : '✓'}
              </span>
              <span>{model}</span>
              {model === selectedModel && (
                <small>Selected</small>
              )}
            </div>
          ))}
        </article>

        <article className="system-panel dataset-panel">
          <div className="system-panel-heading">
            <div>
              <span className="system-panel-icon">▤</span>
              <h2>Dataset</h2>
            </div>
            <span className="system-small-badge">TN3K</span>
          </div>

          <div className="dataset-count">
            <strong>614</strong>
            <span>Test Images</span>
          </div>

          <div className="system-info-row">
            <span>Dataset</span>
            <strong>TN3K</strong>
          </div>
          <div className="system-info-row">
            <span>Evaluation Split</span>
            <strong>Test Set</strong>
          </div>
          <div className="system-info-row">
            <span>Image Type</span>
            <strong>Ultrasound</strong>
          </div>
        </article>
      </section>

      <section className="system-status-strip">
        <div className="system-status-title">
          <span>⌁</span>
          <strong>System Components</strong>
        </div>
        <div className="system-status-item">
          <i />
          Backend API configured
        </div>
        <div className="system-status-item">
          <i />
          Model integration
        </div>
        <div className="system-status-item">
          <i />
          TN3K evaluation data
        </div>
        <div className="system-status-item">
          <i />
          Image visualization
        </div>
      </section>

      <section className="system-bottom-grid">

        <article className="system-panel modules-panel">
          <div className="system-panel-heading">
            <div>
              <span className="system-panel-icon">⊞</span>
              <h2>System Modules</h2>
            </div>
            <span className="architecture-label">
              Core Components of ThyroVision AI
            </span>
          </div>

          <div className="system-modules-grid">
            {modules.map((module) => (
              <div className="system-module-card" key={module.title}>
                <span className="module-icon">{module.icon}</span>
                <strong>{module.title}</strong>
                <p>{module.description}</p>
                <small>{module.status}</small>
              </div>
            ))}
          </div>
        </article>

        <article className="system-panel project-status-panel">
          <div className="system-panel-heading">
            <div>
              <span className="system-panel-icon">⚑</span>
              <h2>Project Status</h2>
            </div>
            <span className="system-small-badge">Research Project</span>
          </div>

          <div className="project-status-intro">
            <strong>Project Components</strong>
            <span>Integration Overview</span>
          </div>

          <div className="project-milestones">
            <div className="milestone-item completed">
              <span>✓</span>
              <strong>Model Development</strong>
              <small>Implemented</small>
            </div>
            <div className="milestone-item completed">
              <span>✓</span>
              <strong>Backend API</strong>
              <small>Integrated</small>
            </div>
            <div className="milestone-item completed">
              <span>✓</span>
              <strong>Frontend</strong>
              <small>Integrated</small>
            </div>
            <div className="milestone-item">
              <span>○</span>
              <strong>Final Validation</strong>
              <small>Pending</small>
            </div>
          </div>

          <div className="project-status-note">
            Project evaluation and validation should be completed
            before any clinical use.
          </div>
        </article>
      </section>

      <p className="system-disclaimer">
        ThyroVision AI is a research prototype. Its outputs are not a
        substitute for professional medical diagnosis.
      </p>
    </div>
  )
}

export default SystemPage
