import { useEffect, useState } from 'react';

import {
  getResearchModels,
  type ResearchModelInfo,
} from '../services/researchApi';

export default function ModelExplorer() {
  const [models, setModels] = useState<ResearchModelInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;

    const loadModels = async () => {
      try {
        setLoading(true);
        setError('');

        const data = await getResearchModels();

        if (cancelled) return;

        setModels(data);

        if (data.length > 0) {
          setSelectedModelId(data[0].id);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Failed to load models.'
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    loadModels();

    return () => {
      cancelled = true;
    };
  }, []);

  const selectedModel = models.find(
    (model) => model.id === selectedModelId
  );

  if (loading) {
    return (
      <div className="model-explorer-state">
        <div className="model-explorer-spinner" />
        <p>Loading model catalog...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="model-explorer-error" role="alert">
        <h2>Unable to load Model Explorer</h2>
        <p>{error}</p>
        <button onClick={() => window.location.reload()}>
          Reload Page
        </button>
      </div>
    );
  }

  return (
    <div className="model-explorer">

      <header className="research-header">
        <div>
          <span className="research-eyebrow">
            THYROVISION AI / V2
          </span>

          <h1>Model Explorer</h1>

          <p>
            Explore model architectures, configurations,
            parameters, and saved validation metrics.
          </p>
        </div>
      </header>

      {/* Model Selection */}

      <section className="model-explorer-selection">
        <div>
          <h2>Available Models</h2>
          <p>
            Select a trained model to inspect its architecture
            and configuration.
          </p>
        </div>

        <div className="model-explorer-grid">
          {models.map((model) => (
            <button
              key={model.id}
              className={
                selectedModelId === model.id
                  ? 'model-explorer-card active'
                  : 'model-explorer-card'
              }
              onClick={() => setSelectedModelId(model.id)}
            >
              <span className="model-explorer-card-status">
                {model.checkpoint_available
                  ? 'Checkpoint Available'
                  : 'Checkpoint Missing'}
              </span>

              <strong>{model.name}</strong>

              <span>{model.architecture}</span>

              <span className="model-explorer-card-parameters">
                {model.parameters.toLocaleString()} parameters
              </span>
            </button>
          ))}
        </div>
      </section>

      {selectedModel && (
        <div className="model-explorer-details">

          {/* Model Overview */}

          <section className="model-explorer-section">
            <div className="model-explorer-section-heading">
              <div>
                <span className="research-eyebrow">
                  SELECTED ARCHITECTURE
                </span>

                <h2>{selectedModel.name}</h2>

                <p>{selectedModel.description}</p>
              </div>

              <span
                className={
                  selectedModel.checkpoint_available
                    ? 'model-explorer-status available'
                    : 'model-explorer-status unavailable'
                }
              >
                {selectedModel.checkpoint_available
                  ? 'Checkpoint Available'
                  : 'Checkpoint Unavailable'}
              </span>
            </div>

            <div className="model-explorer-info-grid">
              <div className="model-explorer-info-card">
                <span>Architecture</span>
                <strong>{selectedModel.architecture}</strong>
              </div>

              <div className="model-explorer-info-card">
                <span>Algorithm</span>
                <strong>{selectedModel.algorithm}</strong>
              </div>

              <div className="model-explorer-info-card">
                <span>Parameters</span>
                <strong>
                  {selectedModel.parameters.toLocaleString()}
                </strong>
              </div>

              <div className="model-explorer-info-card">
                <span>Input Channels</span>
                <strong>
                  {selectedModel.model_config.in_channels}
                </strong>
              </div>

              <div className="model-explorer-info-card">
                <span>Output Channels</span>
                <strong>
                  {selectedModel.model_config.out_channels}
                </strong>
              </div>

              <div className="model-explorer-info-card">
                <span>Residual Connections</span>
                <strong>
                  {selectedModel.model_config.use_residual
                    ? 'Enabled'
                    : 'Disabled'}
                </strong>
              </div>
            </div>
          </section>

          {/* Architecture Components */}

          <section className="model-explorer-section">
            <h2>Architecture Components</h2>

            <p className="model-explorer-muted">
              Main components defined for this model architecture.
            </p>

            <div className="model-explorer-components">
              {selectedModel.components.map((component, index) => (
                <div
                  className="model-explorer-component"
                  key={`${component}-${index}`}
                >
                  <span>
                    {String(index + 1).padStart(2, '0')}
                  </span>

                  <strong>{component}</strong>
                </div>
              ))}
            </div>
          </section>

{/* Architecture Details */}

<section className="model-explorer-section">
  <h2>Architecture Details</h2>

  <p className="model-explorer-muted">
    Technical details of the selected model architecture.
  </p>

  <div className="model-explorer-info-grid">

    <div className="model-explorer-info-card">
      <span>Convolution Block</span>
      <strong>
        {selectedModel.architecture_details.block_type}
      </strong>
    </div>

    <div className="model-explorer-info-card">
      <span>Skip Connections</span>
      <strong>
        {selectedModel.architecture_details.skip_connection}
      </strong>
    </div>

    <div className="model-explorer-info-card">
      <span>Upsampling Method</span>
      <strong>
        {selectedModel.architecture_details.upsampling}
      </strong>
    </div>

    <div className="model-explorer-info-card">
      <span>Attention Mechanism</span>
      <strong>
        {selectedModel.architecture_details.attention
          ? 'Enabled'
          : 'Disabled'}
      </strong>
    </div>

    <div className="model-explorer-info-card">
      <span>Residual Shortcuts</span>
      <strong>
        {selectedModel.architecture_details.residual
          ? 'Enabled'
          : 'Disabled'}
      </strong>
    </div>

    <div className="model-explorer-info-card">
      <span>Final Layer</span>
      <strong>
        {selectedModel.architecture_details.final_layer}
      </strong>
    </div>

  </div>
</section>

          {/* Validation Metrics */}

          <section className="model-explorer-section">
            <h2>Saved Validation Metrics</h2>

            <p className="model-explorer-muted">
              Metrics recorded in the selected model checkpoint.
              These are validation results, not independent test-set results.
            </p>

            <div className="model-explorer-metrics">
              <div className="model-explorer-metric-card">
                <span>Dice Score</span>
                <strong>
                  {selectedModel.metrics.dice.toFixed(4)}
                </strong>
              </div>

              <div className="model-explorer-metric-card">
                <span>IoU Score</span>
                <strong>
                  {selectedModel.metrics.iou.toFixed(4)}
                </strong>
              </div>

              <div className="model-explorer-metric-card">
                <span>Validation Loss</span>
                <strong>
                  {selectedModel.metrics.val_loss.toFixed(4)}
                </strong>
              </div>

              <div className="model-explorer-metric-card">
                <span>Best Epoch</span>
                <strong>
                  {selectedModel.metrics.best_epoch}
                </strong>
              </div>
            </div>
          </section>

          {/* Training Configuration */}

          <section className="model-explorer-section">
            <h2>Training Configuration</h2>

            <div className="model-explorer-config">
              <div>
                <span>Total Epochs</span>
                <strong>
                  {selectedModel.training_config.epochs}
                </strong>
              </div>

              <div>
                <span>Batch Size</span>
                <strong>
                  {selectedModel.training_config.batch_size}
                </strong>
              </div>

              <div>
                <span>Image Size</span>
                <strong>
                  {selectedModel.training_config.image_size} ×{' '}
                  {selectedModel.training_config.image_size}
                </strong>
              </div>

              <div>
                <span>Learning Rate</span>
                <strong>
                  {selectedModel.training_config.learning_rate}
                </strong>
              </div>

              <div>
                <span>Feature Channels</span>
                <strong>
                  {selectedModel.model_config.features.join(', ')}
                </strong>
              </div>

              <div>
                <span>Model Type</span>
                <strong>
                  {selectedModel.model_config.model}
                </strong>
              </div>
            </div>
          </section>

          <p className="research-disclaimer">
            Model information is retrieved from saved checkpoints.
            Validation metrics describe the recorded training run and
            should not be interpreted as clinical performance.
          </p>

        </div>
      )}
    </div>
  );
}