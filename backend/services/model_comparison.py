
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_FILES = {
    "gpu": (
        "GPU",
        PROJECT_ROOT
        / "experiments/v2_evaluation/gpu/benchmark.json",
    ),
    "cpu_fp32": (
        "CPU FP32",
        PROJECT_ROOT
        / "experiments/v2_evaluation/cpu/fp32_val/benchmark.json",
    ),
    "cpu_bf16": (
        "CPU BF16",
        PROJECT_ROOT
        / "experiments/v2_evaluation/cpu/bf16_100img/benchmark.json",
    ),
}


class ModelComparisonError(Exception):
    pass


class ModelComparisonService:

    def _load_benchmark(
        self,
        key: str,
        label: str,
        path: Path,
    ) -> dict[str, Any]:

        if not path.is_file():
            raise ModelComparisonError(
                f"Benchmark file not found: {path.name}"
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            raise ModelComparisonError(
                f"Could not read {path.name}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ModelComparisonError(
                f"Invalid benchmark structure: {path.name}"
            )

        environment = data.get("environment")
        results = data.get("results")

        if not isinstance(environment, dict):
            raise ModelComparisonError(
                f"Missing environment information: {path.name}"
            )

        if not isinstance(results, list):
            raise ModelComparisonError(
                f"Missing results list: {path.name}"
            )

        for row in results:
            if not isinstance(row, dict):
                raise ModelComparisonError(
                    f"Invalid result row: {path.name}"
                )

            if not row.get("model") or not row.get("dtype"):
                raise ModelComparisonError(
                    f"Result row missing model or dtype: {path.name}"
                )

        return {
            "key": key,
            "label": label,
            "source": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "environment": environment,
            "results": results,
            "result_count": len(results),
        }

    def get_comparison(self) -> dict[str, Any]:

        benchmarks = {}

        for key, (label, path) in BENCHMARK_FILES.items():
            benchmarks[key] = self._load_benchmark(
                key,
                label,
                path,
            )

        return {
            "benchmarks": benchmarks,
            "models": [
                "U-Net",
                "Attention U-Net",
                "Residual Attention U-Net",
                "U-Net++",
            ],
            "disclaimer": (
                "Benchmark results are reported separately by "
                "hardware and precision. CPU BF16 results belong "
                "to a separate 100-image experiment and must not "
                "be directly mixed with the other validation results."
            ),
        }


model_comparison_service = ModelComparisonService()
