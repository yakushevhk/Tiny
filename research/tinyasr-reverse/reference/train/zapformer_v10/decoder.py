# Copyright    2021  Xiaomi Corp.        (authors: Fangjun Kuang)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
import torch.nn.functional as F
from scaling import Balancer


class Gate(nn.Module):
    """v7: one scalar, starting at 0 (the LSTM branch's weight in the decoder output)"""

    def __init__(self):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(()))


class Decoder(nn.Module):
    """This class modifies the stateless decoder from the following paper:

        RNN-transducer with stateless prediction network
        https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9054419

    It removes the recurrent connection from the decoder, i.e., the prediction
    network. Different from the above paper, it adds an extra Conv1d
    right after the embedding layer.

    TODO: Implement https://arxiv.org/pdf/2109.07513.pdf
    """

    def __init__(
        self,
        vocab_size: int,
        decoder_dim: int,
        blank_id: int,
        context_size: int,
        lstm_hidden: int = 0,
        dec_conv2_k: int = 0,
    ):
        """
        Args:
          vocab_size:
            Number of tokens of the modeling unit including blank.
          decoder_dim:
            Dimension of the input embedding, and of the decoder output.
          blank_id:
            The ID of the blank symbol.
          context_size:
            Number of previous words to use to predict the next word.
            1 means bigram; 2 means trigram. n means (n+1)-gram.
        """
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=decoder_dim,
        )
        # the balancers are to avoid any drift in the magnitude of the
        # embeddings, which would interact badly with parameter averaging.
        self.balancer = Balancer(
            decoder_dim,
            channel_dim=-1,
            min_positive=0.0,
            max_positive=1.0,
            min_abs=0.5,
            max_abs=1.0,
            prob=0.05,
        )

        self.blank_id = blank_id

        assert context_size >= 1, context_size
        self.context_size = context_size
        self.vocab_size = vocab_size
        self.dec_conv2_k = dec_conv2_k
        k1 = context_size - dec_conv2_k + 1 if dec_conv2_k > 1 else context_size
        assert k1 >= 1, (context_size, dec_conv2_k)
        self.k1 = k1

        if context_size > 1:
            self.conv = nn.Conv1d(
                in_channels=decoder_dim,
                out_channels=decoder_dim,
                kernel_size=k1,
                padding=0,
                groups=decoder_dim // 4,  # group size == 4
                bias=False,
            )
            self.balancer2 = Balancer(
                decoder_dim,
                channel_dim=-1,
                min_positive=0.0,
                max_positive=1.0,
                min_abs=0.5,
                max_abs=1.0,
                prob=0.05,
            )
        else:
            # To avoid `RuntimeError: Module 'Decoder' has no attribute 'conv'`
            # when inference with torch.jit.script and context_size == 1
            self.conv = nn.Identity()
            self.balancer2 = nn.Identity()

        if dec_conv2_k > 1:
            self.conv2_dw = nn.Conv1d(
                in_channels=decoder_dim,
                out_channels=decoder_dim,
                kernel_size=dec_conv2_k,
                padding=0,
                groups=decoder_dim,
                bias=True,
            )
            self.conv2_in = nn.Linear(decoder_dim, decoder_dim, bias=True)
            self.conv2_out = nn.Linear(decoder_dim // 2, decoder_dim, bias=False)
            self.conv2_gate = Gate()

        # v7: an LSTM over the whole history, added through a gate that starts at 0 (the loaded model, exactly)
        self.lstm_hidden = lstm_hidden
        if lstm_hidden:
            self.lstm = nn.LSTM(decoder_dim, lstm_hidden, batch_first=True)
            self.lstm_proj = nn.Linear(lstm_hidden, decoder_dim, bias=False)
            self.lstm_gate_m = Gate()  # a module of its own, so it can take the LSTM's lr_scale

    @property
    def lstm_gate(self):
        return self.lstm_gate_m.g

    def lstm_last(self, hist):
        """v7: the LSTM's output after each history (lists of token ids, -1 = padding, dropped) -> (N, 1, decoder_dim).
        Incremental: the state of each hypothesis (by its place in the batch; a search keeps the order and only drops
        the last ones) is kept and advanced by the tokens added since the last call (a new search: every history is
        just the start token)."""
        seqs = [[t for t in h if t >= 0] for h in hist]
        B, c = len(seqs), getattr(self, "_lstm_cache", None)
        if c is None or B > len(c["n"]) or all(len(s) == 1 for s in seqs) or any(len(s) < c["n"][i] for i, s in enumerate(seqs)):
            z = torch.zeros(1, B, self.lstm_hidden, device=self.lstm_gate.device)
            c = self._lstm_cache = {"n": [0] * B, "h": z, "c": z.clone()}
        while True:
            idx = [i for i in range(B) if c["n"][i] < len(seqs[i])]
            if not idx:
                break
            ii = torch.tensor(idx, device=c["h"].device)
            tok = torch.tensor([seqs[i][c["n"][i]] for i in idx], device=c["h"].device)
            _, (h, cc) = self.lstm(self.embedding(tok).unsqueeze(1), (c["h"][:, ii].contiguous(), c["c"][:, ii].contiguous()))
            c["h"][:, ii], c["c"][:, ii] = h, cc
            for i in idx:
                c["n"][i] += 1
        return (self.lstm_gate * self.lstm_proj(c["h"][0, :B])).unsqueeze(1)

    def forward(self, y: torch.Tensor, need_pad: bool = True, hist=None) -> torch.Tensor:
        """
        Args:
          y:
            A 2-D tensor of shape (N, U).
          need_pad:
            True to left pad the input. Should be True during training.
            False to not pad the input. Should be False during inference.
        Returns:
          Return a tensor of shape (N, U, decoder_dim).
        """
        y = y.to(torch.int64)
        # this stuff about clamp() is a temporary fix for a mismatch
        # at utterance start, we use negative ids in beam_search.py
        embedding_out = self.embedding(y.clamp(min=0)) * (y >= 0).unsqueeze(-1)

        embedding_out = self.balancer(embedding_out)

        if self.context_size > 1:
            embedding_out = embedding_out.permute(0, 2, 1)
            if need_pad is True:
                embedding_out = F.pad(embedding_out, pad=(self.context_size - 1, 0))
            else:
                # During inference time, there is no need to do extra padding
                # as we only need one output
                assert embedding_out.size(-1) == self.context_size
            h1 = F.relu(self.conv(embedding_out))
            if self.dec_conv2_k > 1:
                h1_aligned = self.balancer2(h1[:, :, self.dec_conv2_k - 1:].permute(0, 2, 1))
                c2 = self.conv2_dw(h1).permute(0, 2, 1)
                v, g = self.conv2_in(c2).chunk(2, dim=-1)
                embedding_out = h1_aligned + self.conv2_gate.g * self.conv2_out(v * F.silu(g))
            else:
                embedding_out = self.balancer2(h1.permute(0, 2, 1))

        if self.lstm_hidden:
            if need_pad:  # training: the LSTM over the whole (sos-padded) sequence, one output per position
                h, _ = self.lstm(self.embedding(y.clamp(min=0)))
                embedding_out = embedding_out + self.lstm_gate * self.lstm_proj(h)
            elif hist is not None:  # search: the last output after each hypothesis's history
                embedding_out = embedding_out + self.lstm_last(hist).to(embedding_out.dtype)
        return embedding_out
