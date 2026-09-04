import torch
import torch.nn as nn
import math

class TransformerProps:
    def __init__(self, args: dict = {}):
        self.d_model = args.get("d_model", 512)
        self.d_head = args.get("d_head", 64)
        self.d_ff = args.get("d_ff", 2048)
        self.num_heads = args.get("num_heads", 8)
        self.num_groups = args.get("num_groups", 4)
        self.n = args.get("n", 6)

        # self.max_seq_len = 100
        # self.vocab_dim = 400
        self.enc_max_seq_len = args.get("enc_max_seq_len", 100)
        self.dec_max_seq_len = args.get("dec_max_seq_len", 100)
        self.enc_vocab_dim = args.get("enc_vocab_dim", 400)
        self.dec_vocab_dim = args.get("dec_vocab_dim", 400)


class KVCache:
    def __init__(self):
        self.k = None
        self.v = None

    def __len__(self) -> int:
        """Number of positions cached so far."""
        return 0 if self.k is None else self.k.shape[-2]

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat((self.k, k), dim=-2)
            self.v = torch.cat((self.v, v), dim=-2)

        return self.k, self.v

    def reset(self):
        self.k = None
        self.v = None


class Embedder(nn.Module):
    def __init__(self, vocab_dim, embedding_dim, max_seq_len):
        super(Embedder, self).__init__()

        self.max_seq_len = max_seq_len

        self.embeddings = nn.Embedding(num_embeddings=vocab_dim, embedding_dim=embedding_dim, padding_idx=0)

        self.pos_embeddings = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=embedding_dim)

    def forward(self, X: torch.Tensor, position_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        # X has shape (batch_size, seq_len).
        # position_offset is how many positions already went through the cache, so
        # that a single cached step embeds position t rather than position 0.

        seq_len = X.shape[1]
        if (position_offset + seq_len > self.max_seq_len):
            raise ValueError(
                f"sequence reaches position {position_offset + seq_len}, "
                f"past the {self.max_seq_len} learned position embeddings"
            )

        non_padding_matrix = (X != 0)

        positions = torch.arange(position_offset, position_offset + seq_len, device=X.device)

        position_embeddings = self.pos_embeddings(positions)
        token_embeddings = self.embeddings(X)

        embeddings = token_embeddings + position_embeddings

        return embeddings, non_padding_matrix


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, d_model, d_head, masked=False):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_head = d_head
        self.masked = masked

        self.W_q = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=False)
        self.W_k = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=False)
        self.W_v = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=False)

        self.W_o = nn.Linear(in_features=self.d_head * self.num_heads, out_features=self.d_model)

    def _split_heads(self, X: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len, num_heads * d_head) -> (batch, num_heads, seq_len, d_head)
        batch_size, seq_len, _ = X.shape
        return X.view(batch_size, seq_len, self.num_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, X: torch.Tensor) -> torch.Tensor:
        # (batch, num_heads, seq_len, d_head) -> (batch, seq_len, num_heads * d_head)
        batch_size, _, seq_len, _ = X.shape
        return X.transpose(1, 2).reshape(batch_size, seq_len, self.num_heads * self.d_head)

    def forward(self,
                V_initial: torch.Tensor,
                K_initial: torch.Tensor,
                Q_initial: torch.Tensor,
                key_padding_mask: torch.Tensor = None,
                cache: KVCache = None,
                is_cross_attention: bool = False):
        # Callers pass only the *new* positions in Q/K/V_initial; everything already
        # seen lives in `cache`. key_padding_mask is (batch, kv_len), True where the
        # key is a real token.

        Q = self._split_heads(self.W_q(Q_initial))

        if (is_cross_attention and cache is not None and len(cache) > 0):
            # Encoder states are fixed for the whole decode, so they are projected once.
            K, V = cache.k, cache.v
        else:
            K = self._split_heads(self.W_k(K_initial))
            V = self._split_heads(self.W_v(V_initial))

            if (cache is not None):
                K, V = cache.update(K, V)

        scores: torch.Tensor = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask_value = torch.finfo(scores.dtype).min

        if (key_padding_mask is not None):
            scores = scores.masked_fill(
                ~key_padding_mask[:, None, None, :],
                mask_value
            )

        if (self.masked):
            q_len = Q.shape[-2]
            kv_len = K.shape[-2]
            past_len = kv_len - q_len

            q_positions = torch.arange(past_len, kv_len, device=Q.device).unsqueeze(-1)
            k_positions = torch.arange(kv_len, device=Q.device)
            scores = scores.masked_fill(q_positions < k_positions, mask_value)

        attention_scores = torch.softmax(scores, dim=-1)

        results = attention_scores @ V  # (batch, num_heads, q_len, d_head)
        results = self._merge_heads(results)
        results = self.W_o(results)

        return results, attention_scores

"""
PREVIOUS VERSIONS
"""

class MultiHeadAttentionExtraDim(nn.Module):
    def __init__(self, num_heads, embedding_dim, kq_dim, v_dim, masked=False):
        super(MultiHeadAttentionExtraDim, self).__init__()
        self.num_heads = num_heads
        self.embedding_dim = embedding_dim
        self.kq_dim = kq_dim # d_k
        self.v_dim = v_dim

        self.W_q = nn.Parameter(torch.randn(self.num_heads, self.embedding_dim, self.kq_dim))
        self.W_k = nn.Parameter(torch.randn(self.num_heads, self.embedding_dim, self.kq_dim))
        self.W_v = nn.Parameter(torch.randn(self.num_heads, self.embedding_dim, self.v_dim))

        self.W_o = nn.Linear(in_features=self.v_dim * self.num_heads, out_features=self.embedding_dim)

        self.masked = masked

    def forward(self, Q_initial: torch.Tensor, K_initial: torch.Tensor, V_initial: torch.Tensor, source_matrix = torch.Tensor([1])):
        # -1 is columns of attention matrix, -2 is rows of attention matrix
        # Source matrix is shape (batch_size, seq_len). True if is value, False if is padding or otherwise ignore.

        # Q_initial shape: (batch, num_heads, seq_len, embed_dim) * W_q shape (num_heads, embed_dim, kq_dim)
        # Q shape: (batch, num_heads, seq_len, kq_dim)
        Q = Q_initial @ self.W_q * source_matrix.unsqueeze(-1)
        K = K_initial @ self.W_k * source_matrix.unsqueeze(-1)
        V = V_initial @ self.W_v

        BATCH_SIZE = 3
        SEQ_LEN = Q_initial.shape[2]

        matmul_scaled : torch.Tensor = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / self.kq_dim

        if (self.masked):
            matmul_scaled = torch.tril(matmul_scaled)

        matmul_scaled = matmul_scaled.where(matmul_scaled != 0.0, -1e9) # if matmul_scaled is 0.0, reassign neg inf

        attention_scores = torch.softmax(matmul_scaled, dim=-1) * source_matrix.unsqueeze(-1)

        results = attention_scores @ V

        results = results.permute(0, 2, 3, 1)
        results = results.reshape(Q_initial.shape[0], Q_initial.shape[2], self.v_dim * self.num_heads)
        results = self.W_o(results)

        return results


class SingleAttentionHead(nn.Module):
    def __init__(self, embedding_dim, kq_dim, masked=False):
        super(SingleAttentionHead, self).__init__()
        self.embedding_dim = embedding_dim
        self.kq_dim = kq_dim # d_k

        self.W_q = nn.Linear(in_features=self.embedding_dim, out_features=self.kq_dim, bias=False)
        self.W_k = nn.Linear(in_features=self.embedding_dim, out_features=self.kq_dim, bias=False)
        self.W_v = nn.Linear(in_features=self.embedding_dim, out_features=self.embedding_dim, bias=False)

        self.masked = masked

    def forward(self, Q_initial: torch.Tensor, K_initial: torch.Tensor, V_initial: torch.Tensor, source_matrix = torch.Tensor([1])):
        # -1 is columns of attention matrix, -2 is rows of attention matrix
        # Source matrix is shape (batch_size, seq_len). True if is value, False if is padding or otherwise ignore.

        Q = self.W_q(Q_initial) * source_matrix.unsqueeze(-1)
        K = self.W_k(K_initial) * source_matrix.unsqueeze(-1)
        V = self.W_v(V_initial)

        # (batch, seq_len, kq_dim)

        matmul_scaled : torch.Tensor = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / self.kq_dim

        if (self.masked):
            matmul_scaled = torch.tril(matmul_scaled)

        matmul_scaled = matmul_scaled.where(matmul_scaled != 0.0, -1e9) # if matmul_scaled is 0.0, reassign neg inf

        attention_scores = torch.softmax(matmul_scaled, dim=-1) * source_matrix.unsqueeze(-1)

        results = attention_scores @ V

        return results
