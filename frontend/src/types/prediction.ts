
export type ViewMode = 'fusion' | 'mask' | 'source'

export type PageName =
  | 'imaging'
  | 'models'
  | 'results'
  | 'system'

export interface SelectedImage {
  file: File
  previewUrl: string
}

export interface AnalysisMetrics {
  mask_area?: number
  diameter?: number
  resolution?: string
  unit?: string
}

export interface AnalysisState {
  status: 'idle' | 'loading' | 'success' | 'error'
  message: string
}
