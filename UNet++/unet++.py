import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .blocks import AttentionGate, ConvBlock, EncoderBlock
except ImportError:
    from blocks import AttentionGate, ConvBlock, EncoderBlock


class SqueezeExcitation(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        reduced_channels = max(1, in_channels // reduction)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, reduced_channels)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(reduced_channels, in_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        weights = self.global_avg_pool(x).view(batch_size, channels)
        weights = self.fc1(weights)
        weights = self.relu(weights)
        weights = self.fc2(weights)
        weights = self.sigmoid(weights).view(batch_size, channels, 1, 1)
        return x * weights


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels=3,
        channels=(32, 64, 128, 256),
        multiple_encoders=False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            EncoderBlock(ch_in, ch_out)
            for ch_in, ch_out in zip((in_channels, *channels[:-1]), channels)
        )
        self.multiple_encoders = multiple_encoders
        if multiple_encoders:
            self.squeeze_excitation = nn.ModuleList(
                SqueezeExcitation(channel) for channel in channels
            )
            self.squeeze_excitation_bottom = SqueezeExcitation(channels[-1])

    def forward(self, x):
        features = []
        for block in self.blocks:
            x, skip = block(x)
            features.append(skip)

        if self.multiple_encoders:
            features = [
                attention(feature)
                for attention, feature in zip(self.squeeze_excitation, features)
            ]
            x = self.squeeze_excitation_bottom(x)
        return x, features


class UNetPPNode(nn.Module):
    def __init__(self, channels, deeper_channels, num_skips):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            deeper_channels, channels, kernel_size=2, stride=2
        )
        self.attention_gates = nn.ModuleList(
            AttentionGate(
                in_channels=channels,
                gating_channels=channels,
                inter_channels=max(1, channels // 2),
            )
            for _ in range(num_skips)
        )
        self.fuse = nn.Sequential(
            ConvBlock((num_skips + 1) * channels, channels),
            ConvBlock(channels, channels),
        )

    def forward(self, deeper, skips):
        deeper = self.up(deeper)
        if deeper.shape[-2:] != skips[0].shape[-2:]:
            deeper = F.interpolate(
                deeper,
                size=skips[0].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        filtered_skips = [
            gate(skip, deeper)
            for gate, skip in zip(self.attention_gates, skips)
        ]
        return self.fuse(torch.cat([*filtered_skips, deeper], dim=1))


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depth = len(channels)
        self.nodes = nn.ModuleDict()
        for column in range(1, self.depth + 1):
            for row in range(self.depth - column + 1):
                self.nodes[self._node_name(row, column)] = UNetPPNode(
                    channels[row],
                    channels[min(row + 1, self.depth - 1)],
                    num_skips=column,
                )

    @staticmethod
    def _node_name(row, column):
        return f"x{row}_{column}"

    def forward(self, bottom, encoder_features):
        grid = [[None] * (self.depth + 1) for _ in range(self.depth + 1)]
        for row, feature in enumerate(encoder_features):
            grid[row][0] = feature
        grid[self.depth][0] = bottom

        for column in range(1, self.depth + 1):
            for row in range(self.depth - column + 1):
                skips = [grid[row][previous] for previous in range(column)]
                deeper = grid[row + 1][column - 1]
                grid[row][column] = self.nodes[
                    self._node_name(row, column)
                ](deeper, skips)

        return grid[0][self.depth]


class UNetPP(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        base_channels=32,
        channels=(32, 64, 128, 256),
        multiple_encoders=False,
    ):
        super().__init__()
        if len(channels) < 2:
            raise ValueError("channels must contain at least two levels")
        self.multiple_encoders = multiple_encoders
        if multiple_encoders:
            self.encoders = nn.ModuleList(
                Encoder(in_channels, channels, multiple_encoders=True)
                for _ in range(3)
            )
            self.fuse_features = nn.ModuleList(
                nn.Conv2d(3 * channel, channel, kernel_size=1)
                for channel in channels
            )
            self.fuse_bottom = nn.Conv2d(
                3 * channels[-1], channels[-1], kernel_size=1
            )
        else:
            self.encoder = Encoder(in_channels, channels)

        self.bottom = nn.Sequential(
            ConvBlock(channels[-1], channels[-1]),
            ConvBlock(channels[-1], channels[-1]),
        )
        self.decoder = Decoder(channels)
        self.final_conv = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def forward(self, x):
        if self.multiple_encoders:
            if not isinstance(x, (tuple, list)) or len(x) != 3:
                raise ValueError(
                    "multiple_encoders=True expects "
                    "(axial, coronal, sagittal) input tensors"
                )
            if any(view.shape != x[0].shape for view in x[1:]):
                raise ValueError("All three input views must have matching shapes")

            encoded = [
                encoder(view) for encoder, view in zip(self.encoders, x)
            ]
            bottom = self.fuse_bottom(
                torch.cat([result[0] for result in encoded], dim=1)
            )
            features = [
                fuse(torch.cat([result[1][level] for result in encoded], dim=1))
                for level, fuse in enumerate(self.fuse_features)
            ]
        else:
            if isinstance(x, (tuple, list)):
                raise ValueError("Pass one image tensor unless multiple_encoders=True")
            bottom, features = self.encoder(x)

        bottom = self.bottom(bottom)
        decoded = self.decoder(bottom, features)
        return self.final_conv(decoded)
