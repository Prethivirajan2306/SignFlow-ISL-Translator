
import torch
import torch.nn as nn


class DynamicSignLSTM(nn.Module):

    def __init__(self, input_size=63, hidden_size=64,
                 num_classes=2, dropout=0.3):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        final_output = output[:, -1, :]

        final_output = self.dropout(final_output)

        logits = self.fc(final_output)

        return logits


if __name__ == "__main__":

    model = DynamicSignLSTM()

    dummy_input = torch.randn(4, 30, 63)

    output = model(dummy_input)

    print("Dynamic LSTM Model Created!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    print("\nModel architecture:")
    print(model)
