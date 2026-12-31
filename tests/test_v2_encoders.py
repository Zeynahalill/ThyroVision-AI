import pytest
import torch

from models.v2.encoder_unet import EncoderUNet


@pytest.mark.parametrize("encoder_name", ["vgg19", "mobilenet_v2", "mobilenet_v3"])
def test_encoder_unet_output_shape_without_downloads(encoder_name):
    model = EncoderUNet(encoder_name, pretrained=False)
    output = model(torch.randn(1, 1, 256, 256))
    assert output.shape == (1, 1, 256, 256)


def test_mobilenet_v4_output_shape_without_downloads():
    pytest.importorskip("timm")
    model = EncoderUNet("mobilenet_v4", pretrained=False)
    output = model(torch.randn(1, 1, 256, 256))
    assert output.shape == (1, 1, 256, 256)
