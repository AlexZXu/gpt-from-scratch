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

class Embedder(nn.Module):
    def __init__(self, vocab_dim, embedding_dim, max_seq_len):
        super(Embedder, self).__init__()

        self.embeddings = nn.Embedding(num_embeddings=vocab_dim, embedding_dim=embedding_dim, padding_idx=0)

        self.pos_embeddings = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=embedding_dim)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # X initially has shape (batch_size, )

        non_padding_matrix = (X != 0)

        positions = torch.arange(X.shape[1], device=X.device).expand(size=X.shape)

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

        self.W_q = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=None)
        self.W_k = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=None)
        self.W_v = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=None)

        self.W_o = nn.Linear(in_features=self.d_head * self.num_heads, out_features=self.d_model)

        self.masked = masked

    def forward(self, 
                V_initial: torch.Tensor, 
                K_initial: torch.Tensor, 
                Q_initial: torch.Tensor, 
                key_padding_mask=None,
                kv_cache=None,
                mode="self",
                training=True):
        # -1 is columns of attention matrix, -2 is rows of attention matrix
        # Source matrix is shape (batch_size, seq_len). True if is value, False if is padding or otherwise ignore.
        
        batch_size = Q_initial.shape[0]
        Q_seq_len = Q_initial.shape[1]
        K_seq_len = K_initial.shape[1]

        # Q_initial shape: (batch, seq_len, embed_dim) * W_q shape (num_heads, embed_dim, kq_dim * num_heads)
        # Q shape: (batch, seq_len, kq_dim * num_heads) -> (batch, seq_len, num_heads, kq_dim) -> (batch, num_heads, seq_len, kq_dim)
        # K shape: (batch, num_heads, seq_len, kq_dim)
        # V shape: (batch, num_heads, seq_len, v_dim)
        if (training):
            Q = self.W_q(Q_initial)
            K = self.W_k(K_initial)
            V = self.W_v(V_initial)
        else:
            last_input = Q_initial[:, -1, :].unsqueeze(1)

            Q = self.W_q(last_input)
            if (mode == "self"):
                if (kv_cache is None):
                    kv_cache = {}

                    K = self.W_k(K_initial)
                    V = self.W_v(V_initial)
                    kv_cache["K"] = K
                    kv_cache["V"] = V
                else:
                    kv_cache["K"] = torch.concat((kv_cache["K"], self.W_k(last_input)), dim=1)
                    kv_cache["V"] = torch.concat((kv_cache["V"], self.W_v(last_input)), dim=1)

                    K = kv_cache["K"]
                    V = kv_cache["V"]
            elif (mode == "cross"):
                if (kv_cache is None):
                    kv_cache = {}

                    K = self.W_k(K_initial)
                    V = self.W_v(V_initial)
                    kv_cache["K"] = K
                    kv_cache["V"] = V
                else: 
                    K = kv_cache["K"]
                    V = kv_cache["V"]


        Q = Q.reshape(Q.shape[0], Q.shape[1], self.num_heads, self.d_head).permute(0, 2, 1, 3)
        K = K.reshape(K.shape[0], K.shape[1], self.num_heads, self.d_head).permute(0, 2, 1, 3)
        V = V.reshape(V.shape[0], V.shape[1], self.num_heads, self.d_head).permute(0, 2, 1, 3)

        scores : torch.Tensor = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)

        if (key_padding_mask is not None):
            scores = scores.masked_fill(
                ~key_padding_mask[:, None, None, :], 
                -torch.inf
            )

        if (self.masked):
            causal_mask = torch.tril(torch.ones(size=(Q_seq_len, K_seq_len), dtype=torch.bool, device=Q.device))
            scores = scores.masked_fill(~causal_mask, -torch.inf)

        attention_scores = torch.softmax(scores, dim=-1)

        results = attention_scores @ V # (batches, num_heads, seq_len, v_dim)

        results = results.permute(0, 2, 1, 3) # (batches, seq_len, num_heads, v_dim)
        results = results.reshape(results.shape[0], results.shape[1], self.d_head * self.num_heads)

        results = self.W_o(results)
        
        return results, attention_scores, kv_cache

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




