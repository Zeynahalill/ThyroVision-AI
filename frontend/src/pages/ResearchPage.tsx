

import '../styles/research.css';
import ModelExplorer from '../components/ModelExplorer';
import XAIExplorer from '../components/XAIExplorer';
import TrainingMonitor from '../components/TrainingMonitor';
import ModelComparison from '../components/ModelComparison';

import { useEffect, useState } from 'react';

import {
  streamLayerMonitor,
  type LayerMonitorResponse,
  type LayerStreamComplete,
  type ResearchModel,
  type LayerResult,
} from '../services/researchApi';

import {
  saveLayerRecording,
  getLayerRecordings,
  deleteLayerRecording,
  type LayerRecording,
} from '../services/layerRecordingStorage';

// ==========================================
// Types
// ==========================================

export type ResearchTab =
  | 'layers'
  | 'training'
  | 'comparison'
  | 'xai'
  | 'tensorboard'
  | 'models';

interface ResearchPageProps {
  voiceTab?: ResearchTab | null;
}

// ==========================================
// Model Options
// ==========================================

const MODEL_OPTIONS: {
  value: ResearchModel;
  label: string;
}[] = [
  {
    value: 'baseline_unet_v1',
    label: 'Baseline U-Net',
  },
  {
    value: 'attention_unet_v1',
    label: 'Attention U-Net',
  },
  {
    value: 'res_attention_unet_v1',
    label: 'Residual Attention U-Net',
  },
  {
    value: 'unet_plus_plus_v1',
    label: 'U-Net++',
  },
];

// ==========================================
// Research Dashboard
// ==========================================

export default function ResearchPage({
  voiceTab = null,
}: ResearchPageProps) {
  // Model selection
  const [selectedModel, setSelectedModel] =
    useState<ResearchModel>('baseline_unet_v1');

  // Image selection
  const [selectedFile, setSelectedFile] =
    useState<File | null>(null);

  // Layer analysis result
  const [result, setResult] =
    useState<LayerMonitorResponse | null>(null);

  // Loading and error states
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [streaming, setStreaming] = useState(false);

  // Layer Explorer states
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [previewUrl, setPreviewUrl] = useState('');

  // Research tabs
  const [researchTab, setResearchTab] =
    useState<ResearchTab>('layers');

  // Layer Recording states
  const [savedRecordings, setSavedRecordings] =
    useState<LayerRecording[]>([]);

  const [recordingName, setRecordingName] =
    useState('');

  const [activeRecordingId, setActiveRecordingId] =
    useState<string | null>(null);

  // ==========================================
  // Load Saved Layer Recordings
  // ==========================================

  useEffect(() => {
    const loadRecordings = async () => {
      try {
        const recordings = await getLayerRecordings();
        setSavedRecordings(recordings);
      } catch (error) {
        console.error(
          'Failed to load layer recordings:',
          error
        );
      }
    };

    loadRecordings();
  }, []);

  // ==========================================
  // Voice Interface Integration
  // ==========================================

  useEffect(() => {
    if (voiceTab) {
      setResearchTab(voiceTab);
      setIsPlaying(false);
    }
  }, [voiceTab]);

  // ==========================================
  // Image Preview Management
  // ==========================================

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('');
      return;
    }

    const url = URL.createObjectURL(selectedFile);

    setPreviewUrl(url);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  // ==========================================
  // File Upload
  // ==========================================

  const handleFileChange = (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image file.');
      return;
    }

    setSelectedFile(file);
    setResult(null);
    setSelectedLayer(0);
    setIsPlaying(false);
    setActiveRecordingId(null);
    setError('');
  };

  // ==========================================
  // Run Live Layer Analysis
  // ==========================================

  const handleRunAnalysis = async () => {
    if (!selectedFile) {
      setError('Please upload an image first.');
      return;
    }

    try {
      setLoading(true);
      setStreaming(true);
      setError('');
      setResult(null);
      setSelectedLayer(0);
      setIsPlaying(false);
      setActiveRecordingId(null);

      const streamedLayers: LayerResult[] = [];

      await streamLayerMonitor(
        selectedFile,
        selectedModel,

        // Called when a real layer event arrives.
        (layer) => {
          streamedLayers.push(layer);

          setResult((previous) => ({
            model_name: selectedModel,
            architecture:
              previous?.architecture ?? selectedModel,
            device:
              previous?.device ?? 'Processing...',
            input_shape:
              previous?.input_shape ?? [],
            original_image_size:
              previous?.original_image_size ?? {
                height: 0,
                width: 0,
              },
            layers: [...streamedLayers],
            layer_count: streamedLayers.length,
            output_shape:
              previous?.output_shape ?? [],
            prediction_mask_base64:
              previous?.prediction_mask_base64 ?? '',
            probability_map_base64:
              previous?.probability_map_base64 ?? '',
            disclaimer:
              previous?.disclaimer ??
              'Research visualization only.',
          }));

          setSelectedLayer(streamedLayers.length - 1);
        },

        // Called when model inference finishes.
        (finalResult: LayerStreamComplete) => {
          setResult({
            ...finalResult,
            layers: [...streamedLayers],
          });
        }
      );
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'An unexpected error occurred.'
      );
    } finally {
      setLoading(false);
      setStreaming(false);
    }
  };

  // ==========================================
  // Save Layer Recording
  // ==========================================

  const handleSaveRecording = async () => {
    if (!result || result.layers.length === 0) {
      setError('No layer analysis available to save.');
      return;
    }

    const selectedModelInfo = MODEL_OPTIONS.find(
      (model) => model.value === selectedModel
    );

    const name = recordingName.trim();

    if (!name) {
      setError('Please enter a recording name.');
      return;
    }

    const recording: LayerRecording = {
      id: crypto.randomUUID(),
      name,
      modelName: selectedModel,
      architecture:
        selectedModelInfo?.label ?? selectedModel,
      createdAt: new Date().toISOString(),
      layers: result.layers,
    };

    try {
      await saveLayerRecording(recording);

      setSavedRecordings((previous) => [
        recording,
        ...previous,
      ]);

      setRecordingName('');
      setActiveRecordingId(null);
      setError('');
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Failed to save recording.'
      );
    }
  };

  // ==========================================
  // Current Layer
  // ==========================================

  const activeLayers =
    activeRecordingId
      ? savedRecordings.find(
          (recording) =>
            recording.id === activeRecordingId
        )?.layers ?? []
      : result?.layers ?? [];

  const currentLayer = activeLayers[selectedLayer];

  // ==========================================
  // Layer Animation
  // ==========================================

  useEffect(() => {
    if (!isPlaying || activeLayers.length <= 1) {
      return;
    }

    const interval = window.setInterval(() => {
      setSelectedLayer((current) => (
        (current + 1) % activeLayers.length
      ));
    }, 1200);

    return () => {
      window.clearInterval(interval);
    };
  }, [isPlaying, activeLayers.length]);

  // ==========================================
  // Render
  // ==========================================

  return (
    <section className="research-page">

      {/* ================================== */}
      {/* Research Navigation Tabs           */}
      {/* ================================== */}

      <div className="research-tabs">

        <button
          className={
            researchTab === 'layers' ? 'active' : ''
          }
          onClick={() => {
            setResearchTab('layers');
            setIsPlaying(false);
          }}
        >
          Layer Explorer
        </button>

        <button
          className={
            researchTab === 'models' ? 'active' : ''
          }
          onClick={() => {
            setResearchTab('models');
            setIsPlaying(false);
          }}
        >
          Model Explorer
        </button>

        <button
          className={
            researchTab === 'training' ? 'active' : ''
          }
          onClick={() => {
            setResearchTab('training');
            setIsPlaying(false);
          }}
        >
          Training Monitor
        </button>

        <button
          className={
            researchTab === 'comparison' ? 'active' : ''
          }
          onClick={() => {
            setResearchTab('comparison');
            setIsPlaying(false);
          }}
        >
          Model Comparison
        </button>

        <button
          className={
            researchTab === 'xai' ? 'active' : ''
          }
          onClick={() => {
            setResearchTab('xai');
            setIsPlaying(false);
          }}
        >
          XAI Explorer
        </button>

        <button
          className={
            researchTab === 'tensorboard' ? 'active' : ''
          }
          onClick={() => {
            setResearchTab('tensorboard');
            setIsPlaying(false);
          }}
        >
          TensorBoard
        </button>

      </div>

      {/* ================================== */}
      {/* Model Explorer                     */}
      {/* ================================== */}

      {researchTab === 'models' && (
        <ModelExplorer />
      )}

      {/* ================================== */}
      {/* Training Monitor                   */}
      {/* ================================== */}

      {researchTab === 'training' && (
        <TrainingMonitor />
      )}

      {/* ================================== */}
      {/* Model Comparison                   */}
      {/* ================================== */}

      {researchTab === 'comparison' && (
        <ModelComparison />
      )}

      {/* ================================== */}
      {/* XAI Explorer                       */}
      {/* ================================== */}

      {researchTab === 'xai' && (
        <XAIExplorer />
      )}

      {/* ================================== */}
      {/* TensorBoard Integration            */}
      {/* ================================== */}

      {researchTab === 'tensorboard' && (
        <div className="tensorboard-container">

          <header className="research-header">

            <div>
              <span className="research-eyebrow">
                THYROVISION AI / V2
              </span>

              <h1>TensorBoard</h1>

              <p>
                Historical training metrics and model
                performance visualization.
              </p>
            </div>

            <a
              href="http://127.0.0.1:6006"
              target="_blank"
              rel="noopener noreferrer"
              className="tensorboard-open-link"
            >
              Open TensorBoard ↗
            </a>

          </header>

          <div className="tensorboard-frame-wrapper">

            <iframe
              src="http://127.0.0.1:6006"
              title="ThyroVision AI TensorBoard"
              className="tensorboard-frame"
            />

          </div>

          <p className="research-disclaimer">
            These TensorBoard logs are imported from
            historical CSV training records and do not
            represent a new training session.
          </p>

        </div>
      )}

      {/* ================================== */}
      {/* Layer Explorer                     */}
      {/* ================================== */}

      {researchTab === 'layers' && (
        <>

          {/* Research Header */}

          <header className="research-header">

            <div>
              <span className="research-eyebrow">
                THYROVISION AI / V2
              </span>

              <h1>Research Dashboard</h1>

              <p>
                Explore model execution, feature maps,
                and segmentation outputs.
              </p>
            </div>

          </header>

          {/* Research Controls */}

          <div className="research-controls">

            {/* Model Selection */}

            <div className="research-control">

              <label htmlFor="research-model">
                Select Model
              </label>

              <select
                id="research-model"
                disabled={loading}
                value={selectedModel}
                onChange={(event) => {
                  setSelectedModel(
                    event.target.value as ResearchModel
                  );

                  setResult(null);
                  setSelectedLayer(0);
                  setIsPlaying(false);
                  setActiveRecordingId(null);
                }}
              >

                {MODEL_OPTIONS.map((model) => (
                  <option
                    key={model.value}
                    value={model.value}
                  >
                    {model.label}
                  </option>
                ))}

              </select>

            </div>

            {/* Image Upload */}

            <div className="research-control">

              <label htmlFor="research-image">
                Upload Ultrasound Image
              </label>

              <input
                id="research-image"
                type="file"
                accept="image/*"
                disabled={loading}
                onChange={handleFileChange}
              />

            </div>

            {/* Run Analysis */}

            <button
              className="research-run-button"
              onClick={handleRunAnalysis}
              disabled={!selectedFile || loading}
            >
              {loading
                ? 'Analyzing...'
                : 'Run Layer Analysis'}
            </button>

          </div>

          {/* Error Message */}

          {error && (
            <div
              className="research-error"
              role="alert"
            >
              {error}
            </div>
          )}

          {/* Loading Message */}

          {loading && (
            <div className="research-loading">
              {streaming
                ? 'Live streaming: receiving layer activations...'
                : 'Preparing model analysis...'}
            </div>
          )}

          {/* Input Image Preview */}

          {previewUrl && (
            <div className="research-preview">

              <h2>Input Image</h2>

              <img
                src={previewUrl}
                alt="Uploaded ultrasound"
              />

            </div>
          )}

          {/* ================================== */}
          {/* Analysis Results                   */}
          {/* ================================== */}

          {result && (
            <div className="research-results">

              <h2>Analysis Overview</h2>

              {/* Summary */}

              <div className="research-summary">

                <div>
                  <span>Architecture</span>
                  <strong>{result.architecture}</strong>
                </div>

                <div>
                  <span>Device</span>
                  <strong>{result.device}</strong>
                </div>

                <div>
                  <span>Captured Layers</span>
                  <strong>{result.layer_count}</strong>
                </div>

                <div>
                  <span>Output Shape</span>
                  <strong>
                    {result.output_shape.join(' × ')}
                  </strong>
                </div>

              </div>

              {/* Segmentation Outputs */}

              {(result.prediction_mask_base64 ||
                result.probability_map_base64) && (
                <div className="research-output-images">

                  {result.prediction_mask_base64 && (
                    <div>
                      <h3>Prediction Mask</h3>

                      <img
                        src={`data:image/png;base64,${result.prediction_mask_base64}`}
                        alt="Prediction mask"
                      />
                    </div>
                  )}

                  {result.probability_map_base64 && (
                    <div>
                      <h3>Probability Map</h3>

                      <img
                        src={`data:image/png;base64,${result.probability_map_base64}`}
                        alt="Probability map"
                      />
                    </div>
                  )}

                </div>
              )}

              {/* ================================== */}
              {/* Layer Explorer                    */}
              {/* ================================== */}

              <h2>Layer Explorer</h2>

              {/* Layer Animation Controls */}

              <div className="layer-animation-controls">

                <div className="layer-animation-info">

                  <strong>
                    {activeRecordingId
                      ? 'Saved Recording Playback'
                      : 'Layer Animation'}
                  </strong>

                  <span>
                    Layer {activeLayers.length > 0
                      ? selectedLayer + 1
                      : 0} of {activeLayers.length}
                  </span>

                </div>

                {/* Recording Controls */}

                <div className="layer-recording-controls">

                  <h3>Layer Recording</h3>

                  <div className="layer-recording-input">

                    <input
                      type="text"
                      placeholder="Enter recording name..."
                      value={recordingName}
                      onChange={(event) =>
                        setRecordingName(event.target.value)
                      }
                    />

                    <button
                      onClick={handleSaveRecording}
                      disabled={
                        loading ||
                        !result ||
                        result.layers.length === 0 ||
                        !recordingName.trim()
                      }
                    >
                      Save Recording
                    </button>

                  </div>

                  <p>
                    Save the captured layer activations for later playback.
                  </p>

                </div>

                {/* Saved Recordings */}

                <div className="saved-recordings">

                  <h3>Saved Recordings</h3>

                  {savedRecordings.length === 0 ? (
                    <p>No saved recordings yet.</p>
                  ) : (
                    savedRecordings.map((recording) => (
                      <div
                        className={`saved-recording-item ${
                          activeRecordingId === recording.id
                            ? 'active'
                            : ''
                        }`}
                        key={recording.id}
                      >

                        <div>
                          <strong>{recording.name}</strong>

                          {activeRecordingId === recording.id && (
                            <span className="recording-playing-badge">
                              Currently Playing
                            </span>
                          )}

                          <p>{recording.architecture}</p>

                          <p>
                            Layers: {recording.layers.length}
                          </p>

                          <small>
                            {new Date(
                              recording.createdAt
                            ).toLocaleString()}
                          </small>
                        </div>

                        <div className="saved-recording-actions">

                          <button
                            onClick={() => {
                              setActiveRecordingId(recording.id);
                              setSelectedLayer(0);
                              setIsPlaying(false);
                              setError('');
                            }}
                          >
                            Playback
                          </button>

                          <button
                            onClick={async () => {
                              try {
                                await deleteLayerRecording(
                                  recording.id
                                );

                                setSavedRecordings((previous) =>
                                  previous.filter(
                                    (item) =>
                                      item.id !== recording.id
                                  )
                                );

                                if (
                                  activeRecordingId === recording.id
                                ) {
                                  setActiveRecordingId(null);
                                  setSelectedLayer(0);
                                  setIsPlaying(false);
                                }
                              } catch (err) {
                                setError(
                                  err instanceof Error
                                    ? err.message
                                    : 'Failed to delete recording.'
                                );
                              }
                            }}
                          >
                            Delete
                          </button>

                        </div>

                      </div>
                    ))
                  )}

                </div>

                {/* Progress Bar */}

                <div className="layer-animation-progress">

                  <div
                    className="layer-animation-progress-fill"
                    style={{
                      width: `${
                        activeLayers.length > 0
                          ? ((selectedLayer + 1) /
                              activeLayers.length) * 100
                          : 0
                      }%`,
                    }}
                  />

                </div>

                {/* Animation Buttons */}

                <div className="layer-animation-buttons">

                  <button
                    disabled={activeLayers.length === 0}
                    onClick={() => {
                      if (activeLayers.length === 0) return;

                      setIsPlaying(false);

                      setSelectedLayer((current) => (
                        (current - 1 + activeLayers.length) %
                        activeLayers.length
                      ));
                    }}
                  >
                    Previous
                  </button>

                  <button
                    disabled={activeLayers.length <= 1}
                    onClick={() => {
                      setIsPlaying((current) => !current);
                    }}
                  >
                    {isPlaying ? 'Pause' : 'Play'}
                  </button>

                  <button
                    disabled={activeLayers.length === 0}
                    onClick={() => {
                      if (activeLayers.length === 0) return;

                      setIsPlaying(false);

                      setSelectedLayer((current) => (
                        (current + 1) % activeLayers.length
                      ));
                    }}
                  >
                    Next
                  </button>

                </div>

              </div>

              {/* ================================== */}
              {/* Layer List and Details            */}
              {/* ================================== */}

              <div className="research-layer-layout">

                {/* Layer List */}

                <div className="research-layer-list">

                  {activeLayers.map((layer, index) => (
                    <button
                      key={`${layer.name}-${index}`}
                      className={
                        selectedLayer === index
                          ? 'research-layer-item active'
                          : 'research-layer-item'
                      }
                      onClick={() => {
                        setSelectedLayer(index);
                        setIsPlaying(false);
                      }}
                    >

                      <span>
                        {String(
                          layer.execution_order
                        ).padStart(2, '0')}
                      </span>

                      <strong>{layer.name}</strong>

                    </button>
                  ))}

                </div>

                {/* Selected Layer Details */}

                {currentLayer && (
                  <div className="research-layer-details">

                    <h3>{currentLayer.name}</h3>

                    <p>
                      Layer Type: {currentLayer.type}
                    </p>

                    <p>
                      Execution Order:{' '}
                      {currentLayer.execution_order}
                    </p>

                    <p>
                      Tensor Shape: [
                      {currentLayer.output_shape.join(', ')}
                      ]
                    </p>

                    {/* Feature Map */}

                    <img
                      src={`data:image/png;base64,${currentLayer.image_base64}`}
                      alt={`Feature maps of ${currentLayer.name}`}
                    />

                    {/* Layer Statistics */}

                    <div className="research-layer-stats">

                      <span>
                        Channels: {currentLayer.channels}
                      </span>

                      <span>
                        Displayed:{' '}
                        {currentLayer.displayed_channels}
                      </span>

                      <span>
                        Min: {currentLayer.min.toFixed(4)}
                      </span>

                      <span>
                        Max: {currentLayer.max.toFixed(4)}
                      </span>

                      <span>
                        Mean: {currentLayer.mean.toFixed(4)}
                      </span>

                    </div>

                  </div>
                )}

              </div>

              {/* Disclaimer */}

              <p className="research-disclaimer">
                {result.disclaimer}
              </p>

            </div>
          )}

        </>
      )}

    </section>
  );
}


