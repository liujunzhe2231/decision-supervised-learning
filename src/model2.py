import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_square_subsequent_mask(sz: int, device):
    return (torch.triu(torch.ones((sz, sz), dtype = torch.bool, device = device)) != 1).transpose(0, 1)

# LSTM model. Applied skip connection
class lstm(nn.Module):
    def __init__(
        self,
        input_size: int,
        num_output: int,
        hidden_size: int = 256,
        num_layers: int = 1,
        bidirectional: bool = False,
        proj_size: int = 0,     # set >0 only if your torch build supports it
        dropout: float = 0.0,
        batch_first: bool = True,
    ):
        super().__init__()
        # Some torch builds don’t support proj_size; guard it:
        lstm_kwargs = dict(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
            batch_first=batch_first,
        )
        if proj_size and "proj_size" in nn.LSTM.__init__.__code__.co_varnames:
            lstm_kwargs["proj_size"] = proj_size

        self.rnn = nn.LSTM(**lstm_kwargs)
        out_dim = (proj_size if proj_size else hidden_size) * (2 if bidirectional else 1)
        self.head = nn.Linear(out_dim, num_output)

    def forward(self, x):
        # x: (T,B,F) if batch_first=False, else (B,T,F). We set batch_first=True above.
        # Your code seems to pass (T,F) or (T,B,F). Make sure shapes match:
        if x.dim() == 2:             # (T, F) → (1, T, F)
            x = x.unsqueeze(0)
        out, _ = self.rnn(x)         # (B, T, H*)
        logits = self.head(out)      # (B, T, num_output)
        return logits.squeeze(0)     # back to (T, num_output) if batch size was 1

class trf(nn.Module):
    def __init__(self, input_size: int, num_output: int, max_len: int = 252, nhead: int = 1, dim_feedforward: int = 256, num_layers: int = 1):
        super().__init__()
        self.positional_embedding = nn.Embedding(max_len, input_size)
        layer = nn.TransformerEncoderLayer(d_model = input_size, nhead = nhead, dim_feedforward = dim_feedforward, activation = F.silu)
        self.trf = nn.TransformerEncoder(layer, num_layers = num_layers)
        self.linear = nn.Linear(input_size, num_output, bias = True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.positional_embedding(torch.arange(x.shape[0], device = x.device).flip(0))
        x = F.silu(self.trf(x, mask = generate_square_subsequent_mask(x.shape[0], x.device), is_causal=True)) + x
        return self.linear(x)

# # Mamba Model. Applied skip connection
# class mamba(nn.Module):
#     def __init__(self, input_size: int, num_output: int):
#         super().__init__()
#         self.mamba = Mamba(d_model=input_size)
#         self.linear = nn.Linear(in_features=input_size, out_features=num_output, bias=True)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         x = F.silu(self.mamba(x.view(1, -1, x.shape[1]))[0]) + x
#         x = self.linear(x)
#         return x
