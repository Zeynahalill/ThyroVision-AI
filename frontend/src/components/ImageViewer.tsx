
import type { ViewMode } from '../types/prediction'

interface ImageViewerProps {
  imageUrl: string | null
  maskUrl?: string | null
  overlayUrl?: string | null
  mode: ViewMode
}

function ImageViewer({
  imageUrl,
  maskUrl,
  overlayUrl,
  mode,
}: ImageViewerProps) {
  if (!imageUrl) {
    return (
      <div className="image-viewer empty">
        <div className="empty-icon">▧</div>
        <h3>No Image Selected</h3>
        <p>Import an ultrasound image to begin.</p>
      </div>
    )
  }

  if (mode === 'mask' && !maskUrl) {
    return (
      <div className="image-viewer empty">
        <div className="empty-icon">◈</div>
        <h3>Mask Unavailable</h3>
        <p>A segmentation result is required.</p>
      </div>
    )
  }

  const displayedImage =
    mode === 'mask'
      ? maskUrl
      : mode === 'fusion' && overlayUrl
        ? overlayUrl
        : imageUrl

  return (
    <div className="image-viewer">
      <img
        src={displayedImage!}
        alt={
          mode === 'mask'
            ? 'Segmentation mask'
            : mode === 'fusion' && overlayUrl
              ? 'Ultrasound with segmentation overlay'
              : 'Thyroid ultrasound'
        }
      />

      {mode === 'fusion' && (
        <div className="viewer-label">
          {overlayUrl ? 'SEGMENTATION OVERLAY' : 'OVERLAY PENDING'}
        </div>
      )}

      {mode === 'source' && (
        <div className="viewer-label">
          ORIGINAL ULTRASOUND
        </div>
      )}
    </div>
  )
}

export default ImageViewer
