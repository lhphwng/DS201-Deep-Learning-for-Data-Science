import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from vocab import Vocab


class BahdanauAttention(nn.Module):
    """Additive attention: e_tj = v^T tanh(W_s s_{t-1} + W_h h_j)"""

    def __init__(self, d_model: int):
        super().__init__()
        self.W_s = nn.Linear(d_model, d_model, bias=False)
        self.W_h = nn.Linear(d_model, d_model, bias=True)
        self.v = nn.Linear(d_model, 1, bias=False)

    def project_keys(self, keys: torch.Tensor) -> torch.Tensor:
        return self.W_h(keys)  # (bs, S, d)

    def forward(self, query, keys, proj_keys, mask):
        """
        query:     (bs, d)     - hidden state s_{t-1} của lớp LSTM trên cùng
        keys:      (bs, S, d)  - encoder outputs
        proj_keys: (bs, S, d)  - W_h(keys), tính 1 lần cho cả câu
        mask:      (bs, S)     - True ở vị trí không phải padding
        """
        energy = self.v(torch.tanh(self.W_s(query).unsqueeze(1) + proj_keys)).squeeze(-1)  # (bs, S)
        energy = energy.masked_fill(~mask, float("-inf"))
        attn = F.softmax(energy, dim=-1)  # (bs, S)
        context = torch.bmm(attn.unsqueeze(1), keys).squeeze(1)  # (bs, d)
        return context, attn


class Seq2seqLSTM(nn.Module):
    def __init__(self,
                 d_model: int,
                 n_encoder: int,
                 n_decoder: int,
                 dropout: float,
                 vocab: Vocab,
                 max_len: int = 100):
        super().__init__()

        self.vocab = vocab
        self.d_model = d_model
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder
        self.max_len = max_len

        self.src_embedding = nn.Embedding(vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx)
        self.tgt_embedding = nn.Embedding(vocab.total_tgt_tokens, d_model, padding_idx=vocab.pad_idx)
        self.dropout = nn.Dropout(dropout)

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0,
        )

        self.attention = BahdanauAttention(d_model)

        # input của decoder = [embedding của token trước ; context vector]
        self.decoder = nn.LSTM(
            input_size=2 * d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0,
        )

        # logits = W [s_t ; c_t]
        self.output_head = nn.Linear(2 * d_model, vocab.total_tgt_tokens)
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    # ------------------------------------------------------------------ encoder
    def encode(self, x: torch.Tensor):
        lengths = (x != self.vocab.pad_idx).sum(dim=1).cpu()
        embedded = self.dropout(self.src_embedding(x))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        outputs, state = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=x.size(1))
        # outputs: (bs, S, d); state = (h, c) mỗi cái (layers, bs, d)
        return outputs, state

    def init_decoder_state(self, enc_state):
        h, c = enc_state
        # encoder và decoder cùng số lớp (3) nên dùng thẳng state cuối của encoder
        return h[-self.n_decoder:].contiguous(), c[-self.n_decoder:].contiguous()

    # ------------------------------------------------------------------ decoder
    def decode_step(self, y_prev, state, enc_out, proj_keys, mask):
        """y_prev: (bs,) -> logits (bs, V), state mới"""
        emb = self.dropout(self.tgt_embedding(y_prev))  # (bs, d)
        query = state[0][-1]  # s_{t-1} lớp trên cùng
        context, _ = self.attention(query, enc_out, proj_keys, mask)

        rnn_in = torch.cat([emb, context], dim=-1).unsqueeze(1)  # (bs, 1, 2d)
        out, state = self.decoder(rnn_in, state)
        out = out.squeeze(1)  # (bs, d)

        logits = self.output_head(self.dropout(torch.cat([out, context], dim=-1)))
        return logits, state

    # ------------------------------------------------------------------ train
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: (bs, S) tiếng Anh; y: (bs, T) tiếng Việt, dạng <bos> ... <eos> <pad>"""
        mask = x != self.vocab.pad_idx
        enc_out, enc_state = self.encode(x)
        proj_keys = self.attention.project_keys(enc_out)
        state = self.init_decoder_state(enc_state)

        # teacher forcing: đầu vào y[:, :-1], nhãn y[:, 1:]
        logits = []
        for t in range(y.size(1) - 1):
            logit, state = self.decode_step(y[:, t], state, enc_out, proj_keys, mask)
            logits.append(logit.unsqueeze(1))
        logits = torch.cat(logits, dim=1)  # (bs, T-1, V)

        return self.loss(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1))

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        bs = x.size(0)
        mask = x != self.vocab.pad_idx
        enc_out, enc_state = self.encode(x)
        proj_keys = self.attention.project_keys(enc_out)
        state = self.init_decoder_state(enc_state)

        y_prev = torch.full((bs,), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []
        for _ in range(self.max_len):
            logits, state = self.decode_step(y_prev, state, enc_out, proj_keys, mask)
            y_prev = logits.argmax(dim=-1)
            y_prev = y_prev.masked_fill(finished, self.vocab.pad_idx)
            outputs.append(y_prev.unsqueeze(-1))
            finished = finished | (y_prev == self.vocab.eos_idx)
            if finished.all():
                break

        return torch.cat(outputs, dim=-1)  # (bs, length)
