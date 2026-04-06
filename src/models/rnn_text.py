import torch
import torch.nn as nn


class RNNTextClassifier(nn.Module):
    """Bidirectional LSTM/GRU text classifier.

    This is designed for AG News (4 classes), but num_classes is configurable.
    Input: batch of token indices -> embedding -> BiLSTM/GRU -> pooled representation -> classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 4,
        rnn_type: str = "lstm",
        bidirectional: bool = True,
        dropout: float = 0.5,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)

        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[rnn_type.lower()]
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim

        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        rnn_output_dim = hidden_dim * (2 if bidirectional else 1)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_output_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: (batch_size, seq_len) LongTensor
            lengths: optional (batch_size,) lengths before padding for packing.
        """

        embedded = self.embedding(input_ids)  # (B, T, E)

        if lengths is not None:
            # Pack sequence for efficient RNN processing
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, hidden = self.rnn(packed)
        else:
            outputs, hidden = self.rnn(embedded)

        # For LSTM, hidden is (h_n, c_n); for GRU, it's h_n
        if isinstance(hidden, tuple):  # LSTM
            h_n = hidden[0]
        else:  # GRU
            h_n = hidden

        if self.bidirectional:
            # Concatenate last forward and backward hidden states
            # h_n shape: (num_layers * 2, batch, hidden_dim)
            last_forward = h_n[-2, :, :]
            last_backward = h_n[-1, :, :]
            h_final = torch.cat([last_forward, last_backward], dim=-1)
        else:
            h_final = h_n[-1, :, :]

        h_final = self.dropout(h_final)
        logits = self.fc(h_final)
        return logits
