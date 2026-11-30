

interface ModelSelectorProps {
  selectedModel: string
  onModelChange: (model: string) => void
}

function ModelSelector({
  selectedModel,
  onModelChange,
}: ModelSelectorProps) {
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
        <option value="unet-v1">
          Baseline U-Net V1
        </option>
      </select>

      <p className="model-status">
        Baseline U-Net is ready for inference.
      </p>
    </section>
  )
}

export default ModelSelector
