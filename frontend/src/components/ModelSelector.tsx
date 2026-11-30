
interface ModelSelectorProps {
  selectedModel: string
  onModelChange: (model: string) => void
}

const models = [
  { id: 'baseline_unet_v1', label: 'Baseline U-Net V1' },
  { id: 'attention_unet_v1', label: 'Attention U-Net V1' },
  { id: 'res_attention_unet_v1', label: 'Residual Attention U-Net V1' },
  { id: 'unet_plus_plus_v1', label: 'U-Net++ V1' },
]

function ModelSelector({
  selectedModel,
  onModelChange,
}: ModelSelectorProps) {
  const activeModel = models.find(
    (model) => model.id === selectedModel
  )

  return (
    <section className="model-selector">
      <div className="panel-heading">
        <span className="panel-indicator"></span>
        <h3>Neural Engine</h3>
      </div>

      <label htmlFor="model-select">
        Active segmentation model
      </label>

      <select
        id="model-select"
        value={selectedModel}
        onChange={(event) => onModelChange(event.target.value)}
      >
        {models.map((model) => (
          <option key={model.id} value={model.id}>
            {model.label}
          </option>
        ))}
      </select>

      <p className="model-status">
        {activeModel
          ? `${activeModel.label} selected for inference.`
          : 'Select a segmentation model.'}
      </p>

      <div className="model-benchmark">
        <div className="panel-heading">
          <span className="panel-indicator"></span>
          <h3>Model Evaluation</h3>
        </div>

        <p className="benchmark-description">
          Benchmark results on TN3K test set (614 images)
        </p>

        <div className="benchmark-item">
          <strong>Best Segmentation Quality</strong>
          <span className="benchmark-model">U-Net++</span>
          <div className="benchmark-metrics">
            <span>Dice: 0.823616</span>
            <span>IoU: 0.731499</span>
          </div>
        </div>

        <div className="benchmark-item">
          <strong>Best Efficiency</strong>
          <span className="benchmark-model">Baseline U-Net</span>
          <div className="benchmark-metrics">
            <span>8.53 FPS</span>
            <span>117.22 ms</span>
          </div>
        </div>

        <p className="benchmark-note">
          CPU architecture-level benchmark. Results are for
          research comparison, not production speed guarantees.
        </p>
      </div>
    </section>
  )
}

export default ModelSelector
