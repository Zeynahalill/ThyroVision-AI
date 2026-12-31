

export interface NoduleAnalysis {
  id: number
  unit: string
  area: number
  width: number
  height: number
  long_axis: number
  short_axis: number
  angle_deg: number
  equivalent_diameter: number
  perimeter: number
  aspect_ratio: number
  taller_than_wide: boolean
  circularity: number
  solidity: number
  centroid: number[]
  bbox_px: number[]
  detection_confidence: number | null
  source: string
}


export interface AnalysisResult {
  image_size: {
    height: number
    width: number
  }
  unit: string
  nodule_count: number
  nodules: NoduleAnalysis[]
  models: {
    segmentation: string
  }
}

export interface PredictionResponse {
  filename: string
  analysis: AnalysisResult
  mask_base64: string | null
  overlay_base64: string | null
}
export interface ResearchModel {
  id: string
  name: string
  architecture: string
  algorithm: string
  description: string
  components: string[]

  parameters: number

  model_config: {
    model: string
    use_residual: boolean
    in_channels: number
    out_channels: number
    features: number[]
  }

  training_config: {
    epochs: number
    batch_size: number
    image_size: number
    learning_rate: number
  }

  metrics: {
    dice: number
    iou: number
    val_loss: number
  }

  checkpoint_available: boolean
}

export interface ResearchModelsResponse {
  models: ResearchModel[]
}
const API_URL = 'http://127.0.0.1:8000'

export async function predictImage(
  file: File,
  modelName: string
): Promise<PredictionResponse> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('model_name', modelName)

  const response = await fetch(`${API_URL}/predict`, {
    method: 'POST',
    body: formData,
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(
      data.detail || 'Image analysis failed.'
    )
  }

  return data as PredictionResponse
}
export async function getResearchModels(): Promise<ResearchModelsResponse> {
  const response = await fetch(`${API_URL}/research/models`)

  const data = await response.json()

  if (!response.ok) {
    throw new Error(
      data.detail || 'Failed to load research models.'
    )
  }

  return data as ResearchModelsResponse
}
