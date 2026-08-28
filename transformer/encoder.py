import torch
import torch.nn as nn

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
    def __init__(self, num_heads, embedding_dim, kq_dim, v_dim, masked=False):
        super(MultiHeadAttention, self).__init__()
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

        Q = Q_initial @ self.W_q * source_matrix.unsqueeze(-1)
        K = K_initial @ self.W_k * source_matrix.unsqueeze(-1)
        V = V_initial @ self.W_v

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

        matmul_scaled : torch.Tensor = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / self.kq_dim

        if (self.masked):
            matmul_scaled = torch.tril(matmul_scaled)
        
        matmul_scaled = matmul_scaled.where(matmul_scaled != 0.0, -1e9) # if matmul_scaled is 0.0, reassign neg inf

        attention_scores = torch.softmax(matmul_scaled, dim=-1) * source_matrix.unsqueeze(-1)

        results = attention_scores @ V
        
        return results




