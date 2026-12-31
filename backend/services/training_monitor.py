
import csv
import math
from pathlib import Path

from backend.services.inference import PROJECT_ROOT


TRAINING_HISTORY = {
    "baseline_unet_v1": "experiments/baseline_unet_v1/history.csv",
    "attention_unet_v1": "experiments/attention_unet_v1/history.csv",
    "res_attention_unet_v1": "experiments/res_attention_unet_v1/history.csv",
    "unet_plus_plus_v1": "experiments/unet_plus_plus_v1/history.csv",
}

REQUIRED_COLUMNS = {
    "epoch",
    "train_loss",
    "val_loss",
    "dice",
    "iou",
    "epoch_seconds",
}


class TrainingMonitorError(Exception):
    """Raised when historical training data cannot be read."""


class TrainingMonitorService:
    def get_history(self, model_name: str) -> dict:
        if model_name not in TRAINING_HISTORY:
            raise ValueError(f"Unsupported model: {model_name}")

        csv_path = PROJECT_ROOT / TRAINING_HISTORY[model_name]

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Training history not found for {model_name}"
            )

        rows = []

        try:
            with csv_path.open(
                "r",
                newline="",
                encoding="utf-8-sig",
            ) as csv_file:
                reader = csv.DictReader(csv_file)

                if not reader.fieldnames:
                    raise TrainingMonitorError(
                        "Training history CSV is empty."
                    )

                missing_columns = (
                    REQUIRED_COLUMNS - set(reader.fieldnames)
                )

                if missing_columns:
                    raise TrainingMonitorError(
                        f"Missing CSV columns: {sorted(missing_columns)}"
                    )

                for line_number, row in enumerate(reader, start=2):
                    try:
                        parsed_row = {
                            "epoch": int(row["epoch"]),
                            "train_loss": float(row["train_loss"]),
                            "val_loss": float(row["val_loss"]),
                            "dice": float(row["dice"]),
                            "iou": float(row["iou"]),
                            "epoch_seconds": float(row["epoch_seconds"]),
                        }

                        if not all(
                            math.isfinite(value)
                            for value in parsed_row.values()
                        ):
                            raise ValueError("Non-finite numeric value")

                        rows.append(parsed_row)

                    except (TypeError, ValueError) as exc:
                        raise TrainingMonitorError(
                            f"Invalid data at CSV line {line_number}: {exc}"
                        ) from exc

        except OSError as exc:
            raise TrainingMonitorError(
                f"Could not read training history: {exc}"
            ) from exc

        if not rows:
            raise TrainingMonitorError(
                "No training records were found."
            )

        return {
            "model_name": model_name,
            "source": "historical_csv",
            "total_epochs": len(rows),
            "history": rows,
        }


training_monitor_service = TrainingMonitorService()
