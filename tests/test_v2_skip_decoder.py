import pytest
import torch
from models.v2 import UNetV2SkipDecoder, SEBlock, CBAMBlock, align_spatial_dims


@pytest.mark.parametrize("decoder_type", ["transpose", "bilinear"])
@pytest.mark.parametrize("skip_type", ["none", "se", "cbam"])
@pytest.mark.parametrize("img_size", [(256, 256), (255, 255), (128, 160)])
def test_unet_v2_output_shape_and_compatibility(decoder_type, skip_type, img_size):
    h, w = img_size
    model = UNetV2SkipDecoder(
        in_channels=1,
        out_channels=1,
        decoder_type=decoder_type,
        skip_type=skip_type,
    )
    x = torch.randn(2, 1, h, w)
    out = model(x)
    assert out.shape == (2, 1, h, w), f"Expected {(2, 1, h, w)}, got {out.shape}"
    assert not torch.isnan(out).any(), "Output contains NaNs"


@pytest.mark.parametrize("block_cls", [SEBlock, CBAMBlock])
def test_skip_blocks_flatten_and_shape(block_cls):
    x = torch.randn(2, 64, 32, 32)
    block = block_cls(channels=64)
    out = block(x)
    assert out.shape == x.shape
    # Verify Flatten compatibility
    flat = torch.flatten(out, start_dim=1)
    assert flat.shape == (2, 64 * 32 * 32)


def test_align_spatial_dims():
    x = torch.randn(2, 32, 63, 63)
    target = torch.randn(2, 32, 64, 64)
    aligned = align_spatial_dims(x, target)
    assert aligned.shape[2:] == target.shape[2:]
