
import type { PredictionResponse } from '../services/api'

function ResultsPage({ result }: { result: PredictionResponse | null }) {
  if (!result) {
    return (
      <div className="app-page">
        <p className="eyebrow">AI ANALYSIS OUTPUT</p>
        <h1>Analysis Results</h1>
        <p>No analysis available. Please analyze an image first.</p>
      </div>
    )
  }

  const { analysis } = result

  return (
    <div className="app-page">
      <p className="eyebrow">AI ANALYSIS OUTPUT</p>
      <h1>Analysis Results</h1>
      <p>{result.filename}</p>

      <section className="results-card">
        <h2>Analysis Summary</h2>

        <div className="metric-item">
          <span>Nodule Count</span>
          <strong>{analysis.nodule_count}</strong>
        </div>

        <div className="metric-item">
          <span>Image Resolution</span>
          <strong>{analysis.image_size.width} × {analysis.image_size.height}</strong>
        </div>

        <div className="metric-item">
          <span>Segmentation Model</span>
          <strong>{analysis.models.segmentation}</strong>
        </div>
      </section>

      {analysis.nodules.map((nodule) => (
        <section className="results-card" key={nodule.id}>
          <h2>Nodule #{nodule.id} Measurements</h2>

          {[
            ['Area', `${nodule.area} ${nodule.unit}²`],
            ['Width', `${nodule.width} ${nodule.unit}`],
            ['Height', `${nodule.height} ${nodule.unit}`],
            ['Long Axis', `${nodule.long_axis} ${nodule.unit}`],
            ['Short Axis', `${nodule.short_axis} ${nodule.unit}`],
            ['Angle', `${nodule.angle_deg}°`],
            ['Equivalent Diameter', `${nodule.equivalent_diameter} ${nodule.unit}`],
            ['Perimeter', `${nodule.perimeter} ${nodule.unit}`],
            ['Aspect Ratio', nodule.aspect_ratio],
            ['Taller Than Wide', nodule.taller_than_wide ? 'Yes' : 'No'],
            ['Circularity', nodule.circularity],
            ['Solidity', nodule.solidity],
            ['Detection Confidence', nodule.detection_confidence ?? 'Not available'],
            ['Source', nodule.source],
          ].map(([label, value]) => (
            <div className="metric-item" key={label}>
              <span>{label}</span>
              <strong>{value}</strong>
            </div>
          ))}
        </section>
      ))}

      <section className="results-card">
        <h2>Raw Backend Response</h2>
        <pre>{JSON.stringify(analysis, null, 2)}</pre>
      </section>

      <p className="metrics-note">
        Research prototype only — not for clinical diagnosis.
      </p>
    </div>
  )
}

export default ResultsPage
