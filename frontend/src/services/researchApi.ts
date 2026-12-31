

const API_URL = 'http://127.0.0.1:8000';

export type ResearchModel =
  | 'baseline_unet_v1'
  | 'attention_unet_v1'
  | 'res_attention_unet_v1'
  | 'unet_plus_plus_v1';

export interface LayerResult {
  name: string;
  type: string;
  execution_order: number;
  output_shape: number[];
  image_base64: string;
  channels: number;
  displayed_channels: number;
  min: number;
  max: number;
  mean: number;
}

export interface OriginalImageSize {
  height: number;
  width: number;
}

export interface LayerMonitorResponse {
  model_name: ResearchModel;
  architecture: string;
  device: string;
  input_shape: number[];
  original_image_size: OriginalImageSize;
  layers: LayerResult[];
  layer_count: number;
  output_shape: number[];
  prediction_mask_base64: string;
  probability_map_base64: string;
  disclaimer: string;
}

export async function runLayerMonitor(
  file: File,
  modelName: ResearchModel
): Promise<LayerMonitorResponse> {
  const formData = new FormData();

  formData.append('file', file);
  formData.append('model_name', modelName);

  const response = await fetch(
    `${API_URL}/research/layer-monitor`,
    {
      method: 'POST',
      body: formData,
    }
  );

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);

    throw new Error(
      errorData?.detail || 'Failed to run Layer Monitor'
    );
  }

  return response.json() as Promise<LayerMonitorResponse>;
}

export interface LayerStreamComplete {
  model_name: ResearchModel;
  architecture: string;
  device: string;
  input_shape: number[];
  original_image_size: OriginalImageSize;
  layer_count: number;
  output_shape: number[];
  prediction_mask_base64: string;
  probability_map_base64: string;
  disclaimer: string;
}

export async function streamLayerMonitor(
  file: File,
  modelName: ResearchModel,
  onLayer: (layer: LayerResult) => void,
  onComplete: (result: LayerStreamComplete) => void
): Promise<void> {
  const formData = new FormData();

  formData.append('file', file);
  formData.append('model_name', modelName);

  const response = await fetch(
    `${API_URL}/research/layer-monitor/stream`,
    {
      method: 'POST',
      body: formData,
    }
  );

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);
    throw new Error(
      errorData?.detail || 'Failed to start Layer Streaming.'
    );
  }

  if (!response.body) {
    throw new Error('Streaming response is not available.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { value, done } = await reader.read();

      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split('\n\n');
      buffer = events.pop() ?? '';

      for (const eventText of events) {
        if (!eventText.trim()) continue;

        let eventName = '';
        let dataText = '';

        for (const line of eventText.split('\n')) {
          if (line.startsWith('event:')) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            dataText += line.slice(5).trim();
          }
        }

        if (!dataText) continue;

        const data = JSON.parse(dataText);

        if (eventName === 'layer') {
          onLayer(data as LayerResult);
        } else if (eventName === 'complete') {
          onComplete(data as LayerStreamComplete);
        } else if (eventName === 'error') {
          throw new Error(
            data.message || 'Layer Streaming failed.'
          );
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export interface XAILayerResult {
  name: string;
  cam_base64: string;
  heatmap_base64: string;
  min: number;
  max: number;
  mean: number;
}

export interface XAIResponse {
  model_name: ResearchModel;
  architecture: string;
  use_residual: boolean;
  device: string;
  original_image_size: OriginalImageSize;
  input_shape: number[];
  original_image_base64: string;
  prediction_mask_base64: string;
  probability_map_base64: string;
  layers: XAILayerResult[];
  layer_count: number;
  disclaimer: string;
}

export async function runXAI(
  file: File,
  modelName: ResearchModel
): Promise<XAIResponse> {
  const formData = new FormData();

  formData.append('file', file);
  formData.append('model_name', modelName);

  const response = await fetch(`${API_URL}/research/xai`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);
    throw new Error(errorData?.detail || 'Failed to run Grad-CAM');
  }

  return response.json() as Promise<XAIResponse>;
}
// ==========================================
// Model Explorer / Model Catalog
// ==========================================

export interface ResearchModelMetrics {
  best_epoch: number;
  dice: number;
  iou: number;
  val_loss: number;
}

export interface ResearchModelConfig {
  model: string;
  use_residual: boolean;
  in_channels: number;
  out_channels: number;
  features: number[];
}
export interface ResearchArchitectureDetails {
  block_type: string;
  skip_connection: string;
  upsampling: string;
  attention: boolean;
  residual: boolean;
  final_layer: string;
}

export interface ResearchTrainingConfig {
  epochs: number;
  batch_size: number;
  image_size: number;
  learning_rate: number;
}

export interface ResearchModelInfo {
  id: ResearchModel;
  name: string;
  architecture: string;
  algorithm: string;
  description: string;
  components: string[];
  architecture_details: ResearchArchitectureDetails;
  model_config: ResearchModelConfig;
  training_config: ResearchTrainingConfig;
  parameters: number;
  metrics: ResearchModelMetrics;
  checkpoint_available: boolean;
}

export interface ResearchModelsResponse {
  models: ResearchModelInfo[];
}

export async function getResearchModels(): Promise<ResearchModelInfo[]> {
  const response = await fetch(`${API_URL}/research/models`);

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);

    throw new Error(
      errorData?.detail || 'Failed to load research models.'
    );
  }

  const data =
    (await response.json()) as ResearchModelsResponse;

  return data.models;
}
