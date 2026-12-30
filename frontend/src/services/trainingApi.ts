
const API_URL = 'http://127.0.0.1:8000';

export type TrainingModel =
  | 'baseline_unet_v1'
  | 'attention_unet_v1'
  | 'res_attention_unet_v1'
  | 'unet_plus_plus_v1';

export interface TrainingEpoch {
  epoch: number;
  train_loss: number;
  val_loss: number;
  dice: number;
  iou: number;
  epoch_seconds: number;
}

export interface TrainingHistoryResponse {
  model_name: TrainingModel;
  source: 'historical_csv';
  total_epochs: number;
  history: TrainingEpoch[];
}

export async function getTrainingHistory(
  modelName: TrainingModel
): Promise<TrainingHistoryResponse> {
  const response = await fetch(
    `${API_URL}/research/training-history/${modelName}`
  );

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);

    throw new Error(
      errorData?.detail || 'Failed to load training history'
    );
  }

  return response.json() as Promise<TrainingHistoryResponse>;
}
