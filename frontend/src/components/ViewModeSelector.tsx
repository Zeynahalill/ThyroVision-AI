
import type { ViewMode } from '../types/prediction'

interface ViewModeSelectorProps {
  activeMode: ViewMode
  onModeChange: (mode: ViewMode) => void
}

function ViewModeSelector({
  activeMode,
  onModeChange,
}: ViewModeSelectorProps) {
  const modes: ViewMode[] = ['fusion', 'mask', 'source']

  return (
    <div className="view-mode-selector">
      {modes.map((mode) => (
        <button
          key={mode}
          className={activeMode === mode ? 'mode-button active' : 'mode-button'}
          onClick={() => onModeChange(mode)}
        >
          {mode.toUpperCase()}
        </button>
      ))}
    </div>
  )
}

export default ViewModeSelector
