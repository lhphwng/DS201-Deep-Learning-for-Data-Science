import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from vocab import Vocab


class LuongAttention(nn.Module):
    """Global attention của Luong et al. (2015).
    score(h_t, h_s) = h_t^T h_s          (method="dot")
                    = h_t^T W_a h_s      (method="general")
    """

    def __init__(self, d_model: int, method: str = "general"):
        super().__init__()
        assert method in ("dot", "general")
        self.method = method
        if method == "general":
            self.W_a = nn.Linear(d_model, d_model, bias=False)

    def forward(self, query, keys, mask):
        """
        query: (bs, d)     - h_t của lớp LSTM trên cùng (sau khi decoder chạy bước t)
        keys:  (bs, S, d)  - encoder outputs
        mask:  (bs, S)     - True ở vị trí không phải padding
        """
        if self.method == "general":
            query = self.W_a(query)
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)  # (bs, S)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        context = torch.bmm(attn.unsqueeze(1), keys).squeeze(1)  # (bs, d)
        return context, attn


class Seq2seqLSTM(nn.Module):
    def __init__(self,
                 d_model: int,
                 n_encoder: int,
                 n_decoder: int,
                 dropout: float,
                 vocab: Vocab,
                 score_method: str = "general",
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

        # input feeding: input của decoder = [embedding ; attentional vector của bước trước]
        self.decoder = nn.LSTM(
            input_size=2 * d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0,
        )

        self.attention = LuongAttention(d_model, score_method)
        self.W_c = nn.Linear(2 * d_model, d_model)  # h~_t = tanh(W_c [c_t ; h_t])
        self.output_head = nn.Linear(d_model, vocab.total_tgt_tokens)
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    # ------------------------------------------------------------------ encoder
    def encode(self, x: torch.Tensor):
        lengths = (x != self.vocab.pad_idx).sum(dim=1).cpu()
        embedded = self.dropout(self.src_embedding(x))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        outputs, state = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=x.size(1))
        return outputs, state  # (bs, S, d), ((layers, bs, d), (layers, bs, d))

    def init_decoder_state(self, enc_state):
        h, c = enc_state
        return h[-self.n_decoder:].contiguous(), c[-self.n_decoder:].contiguous()

    # ------------------------------------------------------------------ decoder
    def decode_step(self, y_prev, state, prev_attn_vec, enc_out, mask):
        """y_prev: (bs,) -> logits (bs, V), state mới, attentional vector mới"""
        emb = self.dropout(self.tgt_embedding(y_prev))  # (bs, d)
        rnn_in = torch.cat([emb, prev_attn_vec], dim=-1).unsqueeze(1)  # (bs, 1, 2d)
        out, state = self.decoder(rnn_in, state)
        h_t = out.squeeze(1)  # (bs, d)

        context, _ = self.attention(h_t, enc_out, mask)
        attn_vec = torch.tanh(self.W_c(torch.cat([context, h_t], dim=-1)))  # (bs, d)
        attn_vec = self.dropout(attn_vec)

        logits = self.output_head(attn_vec)
        return logits, state, attn_vec

    # ------------------------------------------------------------------ train
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mask = x != self.vocab.pad_idx
        enc_out, enc_state = self.encode(x)
        state = self.init_decoder_state(enc_state)
        attn_vec = torch.zeros(x.size(0), self.d_model, device=x.device)

        logits = []
        for t in range(y.size(1) - 1):  # teacher forcing
            logit, state, attn_vec = self.decode_step(y[:, t], state, attn_vec, enc_out, mask)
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
        state = self.init_decoder_state(enc_state)
        attn_vec = torch.zeros(bs, self.d_model, device=x.device)

        y_prev = torch.full((bs,), self.vocab.bos_idx, dtype=torch.long, device=x.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []
        for _ in range(self.max_len):
            logits, state, attn_vec = self.decode_step(y_prev, state, attn_vec, enc_out, mask)
            y_prev = logits.argmax(dim=-1)
            y_prev = y_prev.masked_fill(finished, self.vocab.pad_idx)
            outputs.append(y_prev.unsqueeze(-1))
            finished = finished | (y_prev == self.vocab.eos_idx)
            if finished.all():
                break

        return torch.cat(outputs, dim=-1)  # (bs, length)
