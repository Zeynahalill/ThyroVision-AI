import { useEffect, useState } from 'react';
import {
  runXAI,
  type ResearchModel,
  type XAIResponse,
} from '../services/researchApi';
import '../styles/xai-explorer.css';

const MODEL_OPTIONS: { value: ResearchModel; label: string }[] = [
  { value: 'baseline_unet_v1', label: 'Baseline U-Net' },
  { value: 'attention_unet_v1', label: 'Attention U-Net' },
  { value: 'res_attention_unet_v1', label: 'Residual Attention U-Net' },
  { value: 'unet_plus_plus_v1', label: 'U-Net++' },
];

export default function XAIExplorer() {
  const [model, setModel] = useState<ResearchModel>('baseline_unet_v1');
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<XAIResponse | null>(null);
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selected = event.target.files?.[0];

    if (!selected) return;

    if (!selected.type.startsWith('image/')) {
      setError('Please select a valid image file.');
      return;
    }

    setFile(selected);
    setResult(null);
    setSelectedLayer(0);
    setError('');
  };

  const handleRun = async () => {
    if (!file) {
      setError('Please upload an ultrasound image first.');
      return;
    }

    try {
      setLoading(true);
      setError('');
      setResult(null);
      setSelectedLayer(0);

      const data = await runXAI(file, model);
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Grad-CAM analysis failed.'
      );
    } finally {
      setLoading(false);
    }
  };

  const currentLayer = result?.layers[selectedLayer];

  return (
    <section className="xai-explorer">
      <header className="xai-header">
        <div>
          <span className="xai-eyebrow">EXPLAINABLE AI</span>
          <h2>Grad-CAM Explorer</h2>
          <p>
            Visualize image regions that contribute to the model's
            segmentation prediction.
          </p>
        </div>
      </header>

      <div className="xai-controls">
        <div className="xai-control">
          <label htmlFor="xai-model">Select Model</label>
          <select
            id="xai-model"
            value={model}
            onChange={(event) => {
              setModel(event.target.value as ResearchModel);
              setResult(null);
              setSelectedLayer(0);
            }}
          >
            {MODEL_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>

        <div className="xai-control">
          <label htmlFor="xai-image">Upload Ultrasound Image</label>
          <input
            id="xai-image"
            type="file"
            accept="image/*"
            onChange={handleFileChange}
          />
        </div>

        <button
          className="xai-run-button"
          onClick={handleRun}
          disabled={!file || loading}
        >
          {loading ? 'Generating Grad-CAM...' : 'Run XAI Analysis'}
        </button>
      </div>

      {error && <div className="xai-error">{error}</div>}

      {loading && (
        <div className="xai-loading">
          Calculating gradients and generating heatmaps. This may take a
          moment...
        </div>
      )}

      {preview && !result && (
        <div className="xai-preview">
          <h3>Selected Image</h3>
          <img src={preview} alt="Selected ultrasound" />
        </div>
      )}

      {result && (
        <>
          <div className="xai-summary">
            <div>
              <span>Architecture</span>
              <strong>{result.architecture}</strong>
            </div>
            <div>
              <span>Residual Connections</span>
              <strong>{result.use_residual ? 'Enabled' : 'Disabled'}</strong>
            </div>
            <div>
              <span>Device</span>
              <strong>{result.device}</strong>
            </div>
            <div>
              <span>Target Layers</span>
              <strong>{result.layer_count}</strong>
            </div>
            <div>
              <span>Original Image</span>
              <strong>
                {result.original_image_size.width} ×{' '}
                {result.original_image_size.height}
              </strong>
            </div>
          </div>

          <h3 className="xai-section-title">Segmentation Results</h3>

          <div className="xai-image-grid">
            <article>
              <h4>Original Image</h4>
              <img
                src={`data:image/png;base64,${result.original_image_base64}`}
                alt="Original ultrasound"
              />
            </article>

            <article>
              <h4>Prediction Mask</h4>
              <img
                src={`data:image/png;base64,${result.prediction_mask_base64}`}
                alt="Predicted segmentation mask"
              />
            </article>

            <article>
              <h4>Probability Map</h4>
              <img
                src={`data:image/png;base64,${result.probability_map_base64}`}
                alt="Segmentation probability map"
              />
            </article>
          </div>

          <h3 className="xai-section-title">Grad-CAM Layer Analysis</h3>
          <p className="xai-description">
            Select a target layer to inspect its Grad-CAM activation and
            heatmap overlay.
          </p>

          <div className="xai-layer-layout">
            <div className="xai-layer-list">
              {result.layers.map((layer, index) => (
                <button
                  key={layer.name}
                  className={
                    selectedLayer === index ? 'active' : ''
                  }
                  onClick={() => setSelectedLayer(index)}
                >
                  <span>{String(index + 1).padStart(2, '0')}</span>
                  {layer.name}
                </button>
              ))}
            </div>

            {currentLayer && (
              <div className="xai-layer-details">
                <h4>{currentLayer.name}</h4>

                <div className="xai-heatmap-grid">
                  <article>
                    <h5>Grad-CAM Activation</h5>
                    <img
                      src={`data:image/png;base64,${currentLayer.cam_base64}`}
                      alt={`Grad-CAM activation for ${currentLayer.name}`}
                    />
                  </article>

                  <article>
                    <h5>Heatmap Overlay</h5>
                    <img
                      src={`data:image/png;base64,${currentLayer.heatmap_base64}`}
                      alt={`Grad-CAM overlay for ${currentLayer.name}`}
                    />
                  </article>
                </div>

                <div className="xai-layer-stats">
                  <span>Min: {currentLayer.min.toFixed(4)}</span>
                  <span>Max: {currentLayer.max.toFixed(4)}</span>
                  <span>Mean: {currentLayer.mean.toFixed(4)}</span>
                </div>
              </div>
            )}
          </div>

          <p className="xai-disclaimer">{result.disclaimer}</p>
        </>
      )}
    </section>
  );
}