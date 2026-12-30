
import { useEffect, useState } from 'react';

import {
  getTrainingHistory,
  type TrainingEpoch,
  type TrainingModel,
  type TrainingHistoryResponse,
} from '../services/trainingApi';

import '../styles/training-monitor.css';

const MODEL_INFO: {
  id: TrainingModel;
  name: string;
  architecture: string;
  algorithm: string;
  description: string;
  features: string[];
}[] = [
  {
    id: 'baseline_unet_v1',
    name: 'Baseline U-Net',
    architecture: 'U-Net',
    algorithm: 'Encoder–Decoder CNN',
    description:
      'A convolutional encoder-decoder architecture that uses skip connections to preserve spatial information during segmentation.',
    features: [
      'Encoder and Decoder',
      'Skip Connections',
      'Multi-scale Feature Extraction',
    ],
  },
  {
    id: 'attention_unet_v1',
    name: 'Attention U-Net',
    architecture: 'Attention U-Net',
    algorithm: 'Attention-Gated CNN',
    description:
      'Extends U-Net with Attention Gates that help the network focus on relevant image regions and suppress irrelevant features.',
    features: [
      'Attention Gates',
      'Feature Selection',
      'Encoder–Decoder Structure',
    ],
  },
  {
    id: 'res_attention_unet_v1',
    name: 'Residual Attention U-Net',
    architecture: 'Residual Attention U-Net',
    algorithm: 'Residual CNN + Attention Gates',
    description:
      'Combines residual feature learning with attention mechanisms to improve feature representation and focus on relevant regions.',
    features: [
      'Residual Connections',
      'Attention Gates',
      'Enhanced Feature Learning',
    ],
  },
  {
    id: 'unet_plus_plus_v1',
    name: 'U-Net++',
    architecture: 'Nested U-Net',
    algorithm: 'Nested Dense Skip Connections',
    description:
      'Uses nested and dense skip pathways to reduce the semantic gap between encoder and decoder features.',
    features: [
      'Nested Skip Connections',
      'Dense Feature Aggregation',
      'Deep Supervision Architecture',
    ],
  },
];



function createPoints(
  values: number[],
  width: number,
  height: number,
  min: number,
  max: number,
) {
  const range = max - min || 1;

  return values
    .map((value, index) => {
      const x =
        values.length === 1
          ? width / 2
          : (index / (values.length - 1)) * width;

      const y =
        height - ((value - min) / range) * height;

      return `${x},${y}`;
    })
    .join(' ');
}

function TrainingChart({
  title,
  data,
  series,
  colors,
}: {
  title: string;
  data: TrainingEpoch[];
  series: {
    key: keyof TrainingEpoch;
    label: string;
  }[];
  colors: string[];
}) {
  const width = 700;
  const height = 230;

  const values = data.flatMap((epoch) =>
    series.map((item) => Number(epoch[item.key])),
  );

  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const padding = (rawMax - rawMin) * 0.12 || 0.05;

  const min = Math.min(0, rawMin - padding);
  const max = rawMax + padding;

  return (
    <div className="tm-chart-card">
      <h3>{title}</h3>

      <div className="tm-chart-legend">
        {series.map((item, index) => (
          <span key={item.key}>
            <i style={{ background: colors[index] }} />
            {item.label}
          </span>
        ))}
      </div>

      <div className="tm-chart-scroll">
        <svg
          className="tm-chart-svg"
          viewBox={`0 0 ${width + 20} ${height + 45}`}
          role="img"
          aria-label={title}
        >
          {[0, 1, 2, 3, 4].map((step) => {
            const y = (step / 4) * height;

            return (
              <g key={step}>
                <line
                  x1="0"
                  y1={y}
                  x2={width}
                  y2={y}
                  stroke="#dceaf4"
                  strokeDasharray="4 5"
                />

                <text
                  x={width + 8}
                  y={y + 4}
                  fontSize="10"
                  fill="#7891a5"
                >
                  {(max - (step / 4) * (max - min)).toFixed(2)}
                </text>
              </g>
            );
          })}

          {series.map((item, index) => (
            <polyline
              key={item.key}
              points={createPoints(
                data.map((epoch) => Number(epoch[item.key])),
                width,
                height,
                min,
                max,
              )}
              fill="none"
              stroke={colors[index]}
              strokeWidth="2.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          ))}

          <text
            x="0"
            y={height + 27}
            fontSize="11"
            fill="#7891a5"
          >
            Epoch 1
          </text>

          <text
            x={width}
            y={height + 27}
            fontSize="11"
            textAnchor="end"
            fill="#7891a5"
          >
            Epoch {data[data.length - 1]?.epoch}
          </text>
        </svg>
      </div>
    </div>
  );
}

export default function TrainingMonitor() {
  const [selectedModel, setSelectedModel] =
    useState<TrainingModel>('baseline_unet_v1');

  const [result, setResult] =
    useState<TrainingHistoryResponse | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const modelInfo = MODEL_INFO.find(
    (model) => model.id === selectedModel,
  )!;

  useEffect(() => {
    let cancelled = false;

    async function loadHistory() {
      try {
        setLoading(true);
        setError('');
        setResult(null);

        const data = await getTrainingHistory(selectedModel);

        if (!cancelled) {
          setResult(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Failed to load training history.',
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadHistory();

    return () => {
      cancelled = true;
    };
  }, [selectedModel]);

  const history = result?.history ?? [];
  const lastEpoch = history[history.length - 1];

  return (
    <section className="tm-page">
      <header className="tm-header">
        <span className="tm-eyebrow">
          THYROVISION AI / V2
        </span>

        <h2>Training Monitor</h2>

        <p>
          Historical training performance and model architecture analysis.
        </p>

        <span className="tm-history-badge">
          Historical Training Data · CSV
        </span>
      </header>

      <section className="tm-model-selector">
        <label htmlFor="tm-model">
          Select Model
        </label>

        <select
          id="tm-model"
          value={selectedModel}
          onChange={(event) =>
            setSelectedModel(event.target.value as TrainingModel)
          }
        >
          {MODEL_INFO.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </select>
      </section>

      <section className="tm-architecture-card">
        <div className="tm-architecture-heading">
          <div>
            <span>MODEL ARCHITECTURE</span>
            <h3>{modelInfo.name}</h3>
          </div>

          <span className="tm-model-version">V1</span>
        </div>

        <div className="tm-architecture-grid">
          <div>
            <span>Architecture</span>
            <strong>{modelInfo.architecture}</strong>
          </div>

          <div>
            <span>Algorithm</span>
            <strong>{modelInfo.algorithm}</strong>
          </div>

          <div>
            <span>Model ID</span>
            <strong>{modelInfo.id}</strong>
          </div>
        </div>

        <p className="tm-description">
          {modelInfo.description}
        </p>

        <div className="tm-feature-list">
          {modelInfo.features.map((feature) => (
            <span key={feature}>{feature}</span>
          ))}
        </div>
      </section>

      {loading && (
        <div className="tm-message">
          Loading historical training data...
        </div>
      )}

      {error && (
        <div className="tm-error" role="alert">
          {error}
        </div>
      )}

      {result && !loading && lastEpoch && (
        <>
          <div className="tm-section-heading">
            <h3>Training Performance</h3>
            <span>{result.total_epochs} Epochs Recorded</span>
          </div>

          <div className="tm-metrics-grid">
            <div className="tm-metric-card">
              <span>Final Train Loss</span>
              <strong>{lastEpoch.train_loss.toFixed(4)}</strong>
            </div>

            <div className="tm-metric-card">
              <span>Final Validation Loss</span>
              <strong>{lastEpoch.val_loss.toFixed(4)}</strong>
            </div>

            <div className="tm-metric-card">
              <span>Final Dice</span>
              <strong>{lastEpoch.dice.toFixed(4)}</strong>
            </div>

            <div className="tm-metric-card">
              <span>Final IoU</span>
              <strong>{lastEpoch.iou.toFixed(4)}</strong>
            </div>
          </div>

          <div className="tm-charts-grid">
            <TrainingChart
              title="Training vs Validation Loss"
              data={history}
              series={[
                { key: 'train_loss', label: 'Train Loss' },
                { key: 'val_loss', label: 'Validation Loss' },
              ]}
              colors={['#1688c7', '#e59a45']}
            />

            <TrainingChart
              title="Dice Score"
              data={history}
              series={[
                { key: 'dice', label: 'Dice' },
              ]}
              colors={['#20a582']}
            />

            <TrainingChart
              title="IoU Score"
              data={history}
              series={[
                { key: 'iou', label: 'IoU' },
              ]}
              colors={['#8767c8']}
            />
          </div>

          <div className="tm-training-details">
            <h3>Training Details</h3>

            <div>
              <span>First Epoch</span>
              <strong>{history[0].epoch}</strong>
            </div>

            <div>
              <span>Last Epoch</span>
              <strong>{lastEpoch.epoch}</strong>
            </div>

            <div>
              <span>Last Epoch Duration</span>
              <strong>{lastEpoch.epoch_seconds.toFixed(2)} sec</strong>
            </div>

            <div>
              <span>Data Source</span>
              <strong>{result.source}</strong>
            </div>
          </div>
        </>
      )}

      <p className="tm-disclaimer">
        This section displays historical training records from history.csv.
        It does not represent an active or live training process.
      </p>
    </section>
  );
}
