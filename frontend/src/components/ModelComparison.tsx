
import { useEffect, useMemo, useState } from 'react';

import {
  getModelComparison,
  type BenchmarkDataset,
  type BenchmarkResult,
  type ModelComparisonResponse,
} from '../services/comparisonApi';

import '../styles/model-comparison.css';

type BenchmarkKey = 'gpu' | 'cpu_fp32' | 'cpu_bf16';

const MODEL_INFO = [
  {
    name: 'Baseline U-Net',
    benchmarkName: 'U-Net',
    architecture: 'U-Net',
    algorithm: 'Encoder–Decoder CNN',
    description:
      'A convolutional encoder-decoder network using skip connections to preserve spatial information.',
    features: [
      'Encoder and Decoder',
      'Skip Connections',
      'Multi-scale Feature Extraction',
    ],
  },
  {
    name: 'Attention U-Net',
    benchmarkName: 'Attention U-Net',
    architecture: 'Attention U-Net',
    algorithm: 'Attention-Gated CNN',
    description:
      'Extends U-Net with attention gates that help select relevant features from image regions.',
    features: [
      'Attention Gates',
      'Feature Selection',
      'Encoder–Decoder Structure',
    ],
  },
  {
    name: 'Residual Attention U-Net',
    benchmarkName: 'Residual Attention U-Net',
    architecture: 'Residual Attention U-Net',
    algorithm: 'Residual CNN + Attention Gates',
    description:
      'Combines residual feature learning with attention mechanisms.',
    features: [
      'Residual Connections',
      'Attention Gates',
      'Enhanced Feature Learning',
    ],
  },
  {
    name: 'U-Net++',
    benchmarkName: 'U-Net++',
    architecture: 'Nested U-Net',
    algorithm: 'Nested Dense Skip Connections',
    description:
      'Uses nested skip pathways to reduce the semantic gap between encoder and decoder features.',
    features: [
      'Nested Skip Connections',
      'Dense Feature Aggregation',
      'Nested Feature Pathways',
    ],
  },
];

const BENCHMARK_OPTIONS: {
  value: BenchmarkKey;
  label: string;
}[] = [
  { value: 'gpu', label: 'GPU · Tesla T4' },
  { value: 'cpu_fp32', label: 'CPU · FP32' },
  { value: 'cpu_bf16', label: 'CPU · BF16 Experiment' },
];

function formatNumber(
  value: number | null | undefined,
  digits = 3,
) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return 'N/A';
  }

  return value.toFixed(digits);
}

function formatParams(value: number) {
  return `${(value / 1_000_000).toFixed(2)} M`;
}


function MetricBarChart({
  title,
  rows,
  metric,
  suffix,
  digits = 3,
}: {
  title: string;
  rows: {
    label: string;
    value: number | null;
  }[];
  metric: string;
  suffix: string;
  digits?: number;
}) {
  const available = rows.filter(
    (row): row is { label: string; value: number } =>
      row.value !== null &&
      Number.isFinite(row.value),
  );

  const max = Math.max(
    ...available.map((row) => row.value),
    0.000001,
  );

  return (
    <section className="mc-chart-card">
      <h3>{title}</h3>

      {available.length === 0 ? (
        <p className="mc-empty">
          No {metric} measurements available in this experiment.
        </p>
      ) : (
        <div className="mc-bars">
          {available.map((row) => (
            <div className="mc-bar-row" key={row.label}>
              <div className="mc-bar-heading">
                <span>{row.label}</span>
                <strong>
                  {formatNumber(row.value, digits)} {suffix}
                </strong>
              </div>

              <div className="mc-bar-track">
                <div
                  className="mc-bar-fill"
                  style={{
                    width: `${(row.value / max) * 100}%`,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function getBestRow(
  rows: BenchmarkResult[],
  key: 'dice' | 'iou' | 'fps' | 'latency_ms',
  direction: 'max' | 'min',
) {
  const available = rows.filter(
    (row) =>
      row[key] !== null &&
      Number.isFinite(row[key]),
  );

  if (!available.length) return null;

  return available.reduce((best, current) => {
    const a = best[key] as number;
    const b = current[key] as number;

    return direction === 'max'
      ? b > a ? current : best
      : b < a ? current : best;
  });
}

function BenchmarkTable({
  dataset,
}: {
  dataset: BenchmarkDataset;
}) {
  return (
    <div className="mc-table-wrapper">
      <table className="mc-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Precision</th>
            <th>Dice</th>
            <th>IoU</th>
            <th>Latency</th>
            <th>FPS</th>
            <th>Parameters</th>
            <th>Model Size</th>
          </tr>
        </thead>

        <tbody>
          {dataset.results.map((row, index) => (
            <tr key={`${row.model}-${row.dtype}-${index}`}>
              <td>{row.model}</td>
              <td>
                <span className="mc-precision">
                  {row.dtype.toUpperCase()}
                </span>
              </td>
              <td>{formatNumber(row.dice, 4)}</td>
              <td>{formatNumber(row.iou, 4)}</td>
              <td>
                {row.latency_ms === null
                  ? 'N/A'
                  : `${formatNumber(row.latency_ms, 2)} ms`}
              </td>
              <td>{formatNumber(row.fps, 2)}</td>
              <td>{formatParams(row.params)}</td>
              <td>{formatNumber(row.size_mb, 2)} MB</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ModelComparison() {
  const [data, setData] =
    useState<ModelComparisonResponse | null>(null);

  const [selectedBenchmark, setSelectedBenchmark] =
    useState<BenchmarkKey>('gpu');

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let cancelled = false;

    async function loadComparison() {
      try {
        setLoading(true);
        setError('');

        const response = await getModelComparison();

        if (!cancelled) {
          setData(response);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Failed to load comparison data.',
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadComparison();

    return () => {
      cancelled = true;
    };
  }, []);

  const dataset = data?.benchmarks[selectedBenchmark];

  const fp32Rows = useMemo(
    () => dataset?.results.filter((row) => row.dtype === 'fp32') ?? [],
    [dataset],
  );
  const bf16Rows = useMemo(
  () => dataset?.results.filter((row) => row.dtype === 'bf16') ?? [],
  [dataset],
);

  const bestDice = getBestRow(fp32Rows, 'dice', 'max');
  const bestIou = getBestRow(fp32Rows, 'iou', 'max');
  const fastest = getBestRow(fp32Rows, 'latency_ms', 'min');

  const gpuRows = data?.benchmarks.gpu.results ?? [];

  const gpuFp32 = gpuRows.filter((row) => row.dtype === 'fp32');
  const gpuFp16 = gpuRows.filter((row) => row.dtype === 'fp16');

  const selectedEnvironment = dataset?.environment ?? {};

  if (loading) {
    return (
      <section className="mc-page">
        <div className="mc-message">
          Loading model comparison data...
        </div>
      </section>
    );
  }

  if (error || !data || !dataset) {
    return (
      <section className="mc-page">
        <div className="mc-error" role="alert">
          {error || 'Comparison data is unavailable.'}
        </div>
      </section>
    );
  }

  return (
    <section className="mc-page">
      <header className="mc-header">
        <span className="mc-eyebrow">
          THYROVISION AI / V2
        </span>

        <h2>Model Comparison</h2>

        <p>
          Compare model architectures, segmentation accuracy,
          inference speed, and computational complexity.
        </p>

        <span className="mc-data-badge">
          Real Benchmark Data · JSON
        </span>
      </header>

      <section className="mc-model-grid">
        {MODEL_INFO.map((model) => (
          <article className="mc-model-card" key={model.name}>
            <span className="mc-card-eyebrow">
              MODEL ARCHITECTURE
            </span>

            <h3>{model.name}</h3>

            <div className="mc-model-info">
              <div>
                <span>Architecture</span>
                <strong>{model.architecture}</strong>
              </div>

              <div>
                <span>Algorithm</span>
                <strong>{model.algorithm}</strong>
              </div>
            </div>

            <p>{model.description}</p>

            <div className="mc-features">
              {model.features.map((feature) => (
                <span key={feature}>{feature}</span>
              ))}
            </div>
          </article>
        ))}
      </section>

      <section className="mc-benchmark-selector">
        <div>
          <h3>Benchmark Environment</h3>
          <p>Select an experiment to compare its results.</p>
        </div>

        <select
          value={selectedBenchmark}
          onChange={(event) =>
            setSelectedBenchmark(
              event.target.value as BenchmarkKey,
            )
          }
        >
          {BENCHMARK_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </section>

      <section className="mc-environment-card">
        <h3>Experiment Environment</h3>

        <div className="mc-environment-grid">
          <div>
            <span>Device</span>
            <strong>{selectedEnvironment.device ?? 'N/A'}</strong>
          </div>

          <div>
            <span>GPU</span>
            <strong>{selectedEnvironment.gpu ?? 'Not available'}</strong>
          </div>

          <div>
            <span>CPU</span>
            <strong>{selectedEnvironment.cpu ?? 'N/A'}</strong>
          </div>

          <div>
            <span>PyTorch</span>
            <strong>{selectedEnvironment.torch ?? 'N/A'}</strong>
          </div>

          <div>
            <span>Threads</span>
            <strong>{selectedEnvironment.threads ?? 'N/A'}</strong>
          </div>

          <div>
            <span>Recorded Rows</span>
            <strong>{dataset.result_count}</strong>
          </div>
        </div>

        <p className="mc-source">
          Source: {dataset.source}
        </p>
      </section>

      <section className="mc-section">
        <div className="mc-section-heading">
       <h3>
  {selectedBenchmark === 'cpu_bf16'
    ? 'Performance Highlights · FP32 Reference'
    : 'Performance Highlights'}
</h3>
          <span>{dataset.label}</span>
        </div>

        <div className="mc-highlights">
          <div>
            <span>Highest Dice · FP32</span>
            <strong>{bestDice?.model ?? 'N/A'}</strong>
            <small>
              {bestDice ? formatNumber(bestDice.dice, 4) : 'N/A'}
            </small>
          </div>

          <div>
            <span>Highest IoU · FP32</span>
            <strong>{bestIou?.model ?? 'N/A'}</strong>
            <small>
              {bestIou ? formatNumber(bestIou.iou, 4) : 'N/A'}
            </small>
          </div>

          <div>
            <span>Lowest Latency · FP32</span>
            <strong>{fastest?.model ?? 'N/A'}</strong>
            <small>
              {fastest
                ? `${formatNumber(fastest.latency_ms, 2)} ms`
                : 'N/A'}
            </small>
          </div>
        </div>
      </section>

      <section className="mc-charts-grid">
        <MetricBarChart
          title="Dice Score · FP32 Reference"
          metric="Dice"
          suffix=""
          digits={4}
          rows={fp32Rows.map((row) => ({
            label: row.model,
            value: row.dice,
          }))}
        />

        <MetricBarChart
          title="	Inference Latency · FP32 Reference"
          metric="latency"
          suffix="ms"
          digits={2}
          rows={fp32Rows.map((row) => ({
            label: row.model,
            value: row.latency_ms,
          }))}
        />

        <MetricBarChart
          title="IoU Score · FP32 Reference"
          metric="IoU"
          suffix=""
          digits={4}
          rows={fp32Rows.map((row) => ({
            label: row.model,
            value: row.iou,
          }))}
        />

        <MetricBarChart
          title="Inference Throughput · FP32 Reference"
          metric="FPS"
          suffix="FPS"
          digits={2}
          rows={fp32Rows.map((row) => ({
            label: row.model,
            value: row.fps,
          }))}
        />
      </section>

      <section className="mc-section">
        <div className="mc-section-heading">
          <h3>Benchmark Results</h3>
          <span>{dataset.result_count} recorded rows</span>
        </div>

        <BenchmarkTable dataset={dataset} />
      </section>

      {selectedBenchmark === 'gpu' && (
        <section className="mc-section">
          <div className="mc-section-heading">
            <h3>FP32 vs FP16</h3>
            <span>GPU Precision Comparison</span>
          </div>

          <div className="mc-precision-grid">
            {gpuFp32.map((row) => {
              const half = gpuFp16.find(
                (item) => item.model === row.model,
              );

              if (!half) return null;

              return (
                <article
                  className="mc-precision-card"
                  key={row.model}
                >
                  <h4>{row.model}</h4>

                  <div>
                    <span>FP32 Latency</span>
                    <strong>
                      {formatNumber(row.latency_ms, 2)} ms
                    </strong>
                  </div>

                  <div>
                    <span>FP16 Latency</span>
                    <strong>
                      {formatNumber(half.latency_ms, 2)} ms
                    </strong>
                  </div>

                  <div>
                    <span>Speedup</span>
                    <strong>
                      {formatNumber(half.speedup, 2)}x
                    </strong>
                  </div>

                  <div>
                    <span>Mask Agreement</span>
                    <strong>
                      {half.mask_agreement == null
                        ? 'N/A'
                        : `${(half.mask_agreement * 100).toFixed(3)}%`}
                    </strong>
                  </div>

                  <div>
                    <span>FP32 GPU Memory</span>
                    <strong>
                      {formatNumber(row.gpu_peak_mb, 1)} MB
                    </strong>
                  </div>

                  <div>
                    <span>FP16 GPU Memory</span>
                    <strong>
                      {formatNumber(half.gpu_peak_mb, 1)} MB
                    </strong>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      
{selectedBenchmark === 'cpu_bf16' && (
  <section className="mc-section">
    <div className="mc-section-heading">
      <h3>BF16 Accuracy Results</h3>
      <span>CPU · BF16</span>
    </div>

    <div className="mc-precision-grid">
      {bf16Rows.map((row) => (
        <article className="mc-precision-card" key={row.model}>
          <h4>{row.model}</h4>

          <div>
            <span>BF16 Dice</span>
            <strong>{formatNumber(row.dice, 4)}</strong>
          </div>

          <div>
            <span>BF16 IoU</span>
            <strong>{formatNumber(row.iou, 4)}</strong>
          </div>

          <div>
            <span>Dice Change vs FP32</span>
            <strong>
              {formatNumber(row.dice_change, 6)}
            </strong>
          </div>

          <div>
            <span>Mask Agreement vs FP32</span>
            <strong>
              {row.mask_agreement == null
                ? 'N/A'
                : `${(row.mask_agreement * 100).toFixed(3)}%`}
            </strong>
          </div>

          <div>
            <span>BF16 Latency</span>
            <strong>N/A</strong>
          </div>

          <div>
            <span>BF16 FPS</span>
            <strong>N/A</strong>
          </div>
        </article>
      ))}
    </div>

    <div className="mc-message">
      BF16 accuracy and mask agreement were measured, but BF16
      latency and FPS were not measured in this experiment.
      The FP32 values above are reference results, not BF16
      performance measurements.
    </div>
  </section>
)}


      <p className="mc-disclaimer">
        {data.disclaimer}
        {' '}
        Latency is measured separately from dataset accuracy evaluation.
        Missing measurements are displayed as N/A and are not estimated.
      </p>
    </section>
  );
}
