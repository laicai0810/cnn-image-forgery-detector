# ps_detector/model/architecture.py
import torch
import torch.nn as nn
from .. import config


class SingleStreamCNN(nn.Module):
    """A single convolutional stream for one feature type."""

    def __init__(self, input_channels, output_channels_stream=64):
        super(SingleStreamCNN, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, output_channels_stream, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels_stream),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

    def forward(self, x):
        return self.layers(x)


class PSDetectorCNNPyTorch(nn.Module):
    """
    Multi-stream CNN for Photoshop detection.
    Each feature map (RGB, ELA, Noise, etc.) is processed by a separate
    convolutional stream. The outputs are then concatenated and passed
    through fully connected layers for a final prediction.
    """

    def __init__(self):
        super(PSDetectorCNNPyTorch, self).__init__()
        self.streams = nn.ModuleDict()
        total_feature_channels = 0
        stream_output_dim = 64

        if config.USE_RGB_STREAM:
            self.streams['rgb'] = SingleStreamCNN(config.CHANNELS_RGB, stream_output_dim)
            total_feature_channels += stream_output_dim
        if config.USE_ELA_STREAM:
            self.streams['ela'] = SingleStreamCNN(config.CHANNELS_ELA, stream_output_dim)
            total_feature_channels += stream_output_dim
        if config.USE_NOISE_STREAM:
            self.streams['noise'] = SingleStreamCNN(config.CHANNELS_NOISE, stream_output_dim)
            total_feature_channels += stream_output_dim
        if config.USE_HIGHPASS_STREAM:
            self.streams['highpass'] = SingleStreamCNN(config.CHANNELS_HIGHPASS, stream_output_dim)
            total_feature_channels += stream_output_dim
        if config.USE_DCT_STREAM:
            self.streams['dct'] = SingleStreamCNN(config.CHANNELS_DCT, stream_output_dim)
            total_feature_channels += stream_output_dim
        if config.USE_TEXTURE_STREAM:
            self.streams['texture'] = SingleStreamCNN(config.CHANNELS_TEXTURE, stream_output_dim)
            total_feature_channels += stream_output_dim

        if total_feature_channels == 0:
            raise ValueError("At least one feature stream must be enabled in the config.")

        self.final_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(total_feature_channels, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1)  # Output logits for BCEWithLogitsLoss
        )

    def forward(self, *inputs):
        input_map = {}
        idx = 0
        if config.USE_RGB_STREAM:
            input_map['rgb'] = inputs[idx];
            idx += 1
        if config.USE_ELA_STREAM:
            input_map['ela'] = inputs[idx];
            idx += 1
        if config.USE_NOISE_STREAM:
            input_map['noise'] = inputs[idx];
            idx += 1
        if config.USE_HIGHPASS_STREAM:
            input_map['highpass'] = inputs[idx];
            idx += 1
        if config.USE_DCT_STREAM:
            input_map['dct'] = inputs[idx];
            idx += 1
        if config.USE_TEXTURE_STREAM:
            input_map['texture'] = inputs[idx]

        stream_outputs = [self.streams[name](input_map[name]) for name in self.streams]

        merged = torch.cat(stream_outputs, dim=1)
        return self.final_classifier(merged)

