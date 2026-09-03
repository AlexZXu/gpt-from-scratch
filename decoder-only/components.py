import torch
import torch.nn as nn


class Embedder(nn.Module):
    def __init__(self, vocab_dim, embedding_dim):
        super(Embedder, self).__init__()

        self.embeddings = nn.Embedding(num_embeddings=vocab_dim, embedding_dim=embedding_dim, padding_idx=0)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        non_padding_matrix = (X != 0)
        token_embeddings = self.embeddings(X)
        embeddings = token_embeddings
        
        return embeddings, non_padding_matrix
    
class GroupedQueryAttention(nn.Module):
    def __init__(self, embedding_dim, kq_dim, v_dim, num_heads, num_groups, masked=True):
        super(GroupedQueryAttention, self).__init__()

        self.num_groups = num_groups
        self.num_heads = num_heads
        self.embedding_dim = embedding_dim
        self.kq_dim = kq_dim
        self.v_dim = v_dim
        self.masked = masked
        
        self.W_q = nn.Linear(in_features=self.embedding_dim, out_features=self.kq_dim * self.num_heads)
        self.W_k = nn.Linear(in_features=self.embedding_dim, out_features=self.kq_dim * self.num_groups)
        self.W_v = nn.Linear(in_features=self.embedding_dim, out_features=self.v_dim * self.num_groups)

    def forward(self, V_initial: torch.Tensor, K_initial: torch.Tensor, Q_initial: torch.Tensor, source_matrix = torch.Tensor([1])):
        # -1 is columns of attention matrix, -2 is rows of attention matrix
        # Source matrix is shape (batch_size, seq_len). True if is value, False if is padding or otherwise ignore.
        
        Q_seq_len = Q_initial.shape[1]
        K_seq_len = K_initial.shape[1]

        # Q_initial shape: (batch, seq_len, embed_dim) * W_q shape (num_heads, embed_dim, kq_dim * num_heads)
        # Q shape: (batch, seq_len, kq_dim * num_heads) -> (batch, seq_len, num_heads, kq_dim) -> (batch, num_heads, seq_len, kq_dim)
        # K shape: (batch, num_heads, seq_len, kq_dim)
        # V shape: (batch, num_heads, seq_len, v_dim)

        Q = self.W_q(Q_initial)
        K = self.W_k(K_initial)
        V = self.W_v(V_initial)

        Q = Q.reshape(Q.shape[0], Q.shape[1], self.num_heads, self.kq_dim).permute(0, 2, 1, 3)
        K = K.reshape(K.shape[0], K.shape[1], self.num_groups, self.kq_dim).permute(0, 2, 1, 3)
        V = V.reshape(V.shape[0], V.shape[1], self.num_groups, self.v_dim).permute(0, 2, 1, 3)

        # repeat the groups so that they align with the total heads
        K = torch.repeat_interleave(K, int(self.num_heads / self.num_groups), dim=1)
        V = torch.repeat_interleave(V, int(self.num_heads / self.num_groups), dim=1)

        # matmul shape: (batch, heads/groups, seq_len_Q, seq_len_K)
        if (source_matrix.ndim == 2):
            source_matrix = source_matrix.unsqueeze(-1).unsqueeze(1).permute(0, 1, 3, 2)
        
        matmul_scaled : torch.Tensor = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / self.kq_dim

        matmul_scaled = matmul_scaled.masked_fill(~source_matrix, -torch.inf)

        if (self.masked):
            mask = torch.tril(torch.ones(size=(Q_seq_len, K_seq_len), dtype=torch.bool))
            matmul_scaled = matmul_scaled.masked_fill(~mask, -torch.inf)

        attention_scores = torch.softmax(matmul_scaled, dim=-1)

        results = attention_scores @ V # (batches, num_heads, seq_len, v_dim)

        results = results.permute(0, 2, 3, 1) # (batches, seq_len, num_heads, v_dim)
        results = results.reshape(results.shape[0], results.shape[1], self.v_dim * self.num_heads)

        results = self.W_o(results)
        
        return results, attention_scores
    

def main():
    embedder = Embedder(vocab_dim=6, embedding_dim=4)
    gqa = GroupedQueryAttention(embedding_dim=4, kq_dim=3, v_dim=3, num_heads=20, num_groups=4)

    X = torch.tensor([
        [2, 4, 5],
        [3, 2, 1],
        [1, 2, 0]
    ], dtype=torch.int)

    X, source_matrix = embedder(X)
    print(X.shape)
    
    res = gqa(X, X, X, source_matrix=source_matrix)

    print(res.shape)


if (__name__ == "__main__"):
    main()