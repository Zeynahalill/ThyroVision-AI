
import type { AnalysisMetrics } from '../types/prediction'

interface MetricsPanelProps {
  metrics: AnalysisMetrics | null
}

function MetricsPanel({ metrics }: MetricsPanelProps) {
  return (
    <section className="metrics-panel">
      <div className="panel-heading">
        <span className="panel-indicator"></span>
        <h3>Neural Insights</h3>
      </div>

      <div className="metric-item">
        <span>Mask Area</span>
        <strong>
          {metrics?.mask_area ?? '—'}
        </strong>
      </div>

      <div className="metric-item">
        <span>Diameter</span>
        <strong>
          {metrics?.diameter ?? '—'}
        </strong>
      </div>

      <div className="metric-item">
        <span>Resolution</span>
        <strong>
          {metrics?.resolution ?? '—'}
        </strong>
      </div>

      <p className="metrics-note">
        Measurements will appear after successful model inference.
      </p>
    </section>
  )
}

export default MetricsPanel
