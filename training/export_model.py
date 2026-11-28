from pathlib import Path
import torch

# Define checkpoint and output paths
checkpoint_path = Path(
    "training/checkpoints/baseline_unet_v1/best_model.pth"
)

output_path = Path(
    "models/baseline/unet_weights.pth"
)

# Load the best training checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

# Export model weights only
torch.save(
    checkpoint["model_state_dict"],
    output_path
)

print("Model weights exported successfully.")
print("Output:", output_path)
print("Best epoch:", checkpoint["epoch"])
print("Validation Dice:", checkpoint["dice"])
print("Validation IoU:", checkpoint["iou"])
print(
    "Size:",
    round(output_path.stat().st_size / 1024**2, 2),
    "MB"
)