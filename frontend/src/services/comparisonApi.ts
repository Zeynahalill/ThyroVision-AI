
const API_URL = 'http://127.0.0.1:8000';

export interface BenchmarkResult {
  model: string;
  dtype: string;
  subset: string;
  dice: number;
  iou: number;
  precision: number;
  recall: number;
  params: number;
  size_mb: number;
  latency_ms: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  fps: number | null;
  gpu_peak_mb: number | null;
  speedup?: number | null;
  dice_change?: number | null;
  mask_agreement?: number | null;
}

export interface BenchmarkEnvironment {
  torch?: string;
  device?: string;
  cpu?: string;
  gpu?: string;
  cuda?: string;
  threads?: number;
}

export interface BenchmarkDataset {
  key: string;
  label: string;
  source: string;
  environment: BenchmarkEnvironment;
  results: BenchmarkResult[];
  result_count: number;
}

export interface ModelComparisonResponse {
  benchmarks: {
    gpu: BenchmarkDataset;
    cpu_fp32: BenchmarkDataset;
    cpu_bf16: BenchmarkDataset;
  };
  models: string[];
  disclaimer: string;
}

export async function getModelComparison(): Promise<ModelComparisonResponse> {
  const response = await fetch(
    `${API_URL}/research/model-comparison`
  );

  if (!response.ok) {
    throw new Error('Failed to load model comparison data.');
  }

  return response.json();
}
