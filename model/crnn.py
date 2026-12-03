import torch
import torch.nn as nn


class CRNN(nn.Module):

    def __init__(
        self,
        num_classes,
        hidden_size=128,
    ):

        super().__init__()

        # ====================================================
        # CNN FEATURE EXTRACTOR
        # ====================================================

        self.cnn = nn.Sequential(

            # 250 x 57
            nn.Conv2d(
                1,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # 125 x 28

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # 62 x 14

            nn.Conv2d(
                128,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(256),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            ),

            # 62 x 7

            nn.Conv2d(
                256,
                512,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(512),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            ),

            # 62 x 3
        )

        # ====================================================
        # BIDIRECTIONAL LSTM
        # ====================================================

        self.rnn = nn.LSTM(

            input_size=512 * 3,

            hidden_size=hidden_size,

            num_layers=2,

            bidirectional=True,

            batch_first=True,

            dropout=0.2
        )

        # ====================================================
        # CLASSIFIER
        # ====================================================

        self.fc = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x):

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        x = self.cnn(x)

        # Shape:
        # [batch, channels, height, width]

        batch_size = x.size(0)

        channels = x.size(1)

        height = x.size(2)

        width = x.size(3)

        # ----------------------------------------------------
        # Convert CNN feature map into sequence
        # ----------------------------------------------------

        # [B, C, H, W]
        #
        #       ↓
        #
        # [B, W, C, H]

        x = x.permute(
            0,
            3,
            1,
            2
        )

        # [B, W, C*H]

        x = x.reshape(
            batch_size,
            width,
            channels * height
        )

        # ----------------------------------------------------
        # BiLSTM
        # ----------------------------------------------------

        x, _ = self.rnn(x)

        # ----------------------------------------------------
        # Character classification
        # ----------------------------------------------------

        x = self.fc(x)

        # Output:
        #
        # [batch, sequence_length, num_classes]

        return x


# ============================================================
# QUICK MODEL TEST
# ============================================================

if __name__ == "__main__":

    model = CRNN(
        num_classes=25
    )

    dummy_input = torch.randn(
        2,
        1,
        57,
        250
    )

    output = model(
        dummy_input
    )

    print(
        "Input shape :",
        dummy_input.shape
    )

    print(
        "Output shape:",
        output.shape
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Parameters  : {parameters:,}"
    )