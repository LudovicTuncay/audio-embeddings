import torch

from src.models.components.waveform_feature_encoder import WaveformFeatureEncoder


def test_waveform_feature_encoder_output_shape_and_total_patches() -> None:
    encoder = WaveformFeatureEncoder(
        conv_layers_spec=[(8, 4, 2), (16, 3, 2)],
        in_channels=1,
        dropout=0.0,
    )
    x = torch.randn(2, 1, 32)
    out = encoder(x)

    assert out.shape == (2, 7, 16)
    assert encoder.embedding_dim == 16
    assert encoder.total_patches(32) == 7


def test_waveform_feature_encoder_parses_expression_string() -> None:
    encoder = WaveformFeatureEncoder(
        conv_layers_spec="[(8, 4, 2)] + [(8, 3, 2)] * 2",
        in_channels=1,
    )
    x = torch.randn(1, 1, 40)
    out = encoder(x)

    assert out.ndim == 3
    assert out.shape[0] == 1
    assert out.shape[-1] == 8
    assert out.shape[1] == encoder.total_patches(40)
