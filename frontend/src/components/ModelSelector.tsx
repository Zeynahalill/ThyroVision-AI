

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
  return (
    <div className="model-selector">
      <div className="model-selector-title">
        <span className="model-selector-icon">▱</span>
        <h3>Select AI Model</h3>
      </div>

      <div className="model-selector-control">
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
      </div>
    </div>
  )
}

export default ModelSelector
