import torch
import torch.nn as nn
import math

class Embedder(nn.Module):
    def __init__(self, vocab_dim, embedding_dim):
        super(Embedder, self).__init__()

        self.embeddings = nn.Embedding(num_embeddings=vocab_dim, embedding_dim=embedding_dim, padding_idx=0)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key_padding_mask = (X != 0)
        token_embeddings = self.embeddings(X)
        embeddings = token_embeddings
        
        return embeddings, key_padding_mask
    
class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, d_head, num_heads, num_groups, masked=True, has_bias=False):
        super(GroupedQueryAttention, self).__init__()

        self.num_groups = num_groups
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_head = d_head
        self.masked = masked
        self.has_bias = has_bias
        
        self.W_q = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_heads, bias=self.has_bias)
        self.W_k = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_groups, bias=self.has_bias)
        self.W_v = nn.Linear(in_features=self.d_model, out_features=self.d_head * self.num_groups, bias=self.has_bias)

        self.W_o = nn.Linear(in_features=self.d_head * self.num_heads, out_features=self.d_model, bias=self.has_bias)

    def forward(self, V_initial: torch.Tensor, K_initial: torch.Tensor, Q_initial: torch.Tensor, key_padding_mask = None):
        # -1 is columns of attention matrix, -2 is rows of attention matrix
        # Source matrix is shape (batch_size, seq_len). True if is value, False if is padding or otherwise ignore.
        
        batch_size = Q_initial.shape[0]
        Q_seq_len = Q_initial.shape[1]
        K_seq_len = K_initial.shape[1]

        # Q_initial shape: (batch, Q_seq_len, embed_dim) * W_q shape (num_heads, embed_dim, d_head * num_heads)
        # Q shape: (batch, Q_seq_len, d_head * num_heads) -> (batch, Q_seq_len, num_heads, d_head) -> (batch, num_heads, Q_seq_len, d_head)
        # K shape: (batch, num_heads, K_seq_len, d_head)
        # V shape: (batch, num_heads, K_seq_len, d_head)

        Q = self.W_q(Q_initial)
        K = self.W_k(K_initial)
        V = self.W_v(V_initial)

        Q = Q.reshape(batch_size, Q.shape[1], self.num_heads, self.d_head).permute(0, 2, 1, 3)
        K = K.reshape(batch_size, K.shape[1], self.num_groups, self.d_head).permute(0, 2, 1, 3)
        V = V.reshape(batch_size, V.shape[1], self.num_groups, self.d_head).permute(0, 2, 1, 3)

        # repeat the groups so that they align with the total heads
        K = torch.repeat_interleave(K, int(self.num_heads / self.num_groups), dim=1)
        V = torch.repeat_interleave(V, int(self.num_heads / self.num_groups), dim=1)

        scores : torch.Tensor = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head) # (batch, num_heads, Q_seq_len, K_seq_len)

        if (key_padding_mask is not None):
            scores = scores.masked_fill(
                ~key_padding_mask[:, None, None, :], 
                -torch.inf
            )

        if (self.masked):
            causal_mask = torch.tril(torch.ones(size=(Q_seq_len, K_seq_len), dtype=torch.bool, device=Q.device))
            scores = scores.masked_fill(~causal_mask, -torch.inf)

        attention_scores = torch.softmax(scores, dim=-1)

        results = attention_scores @ V # (batches, num_heads, Q_seq_len, d_head)

        results = results.permute(0, 2, 3, 1) # (batches, Q_seq_len, num_heads, d_head)
        results = results.reshape(batch_size, results.shape[1], self.d_head * self.num_heads) 

        results = self.W_o(results)
        
        return results, attention_scores
    

def main():
    embedder = Embedder(vocab_dim=6, embedding_dim=4)
    gqa = GroupedQueryAttention(d_model=4, d_head=3, num_heads=20, num_groups=4)

    X = torch.tensor([
        [2, 4, 5],
        [3, 2, 1],
        [1, 2, 0]
    ], dtype=torch.int)

    X, key_padding_mask = embedder(X)
    
    res, scores = gqa(X, X, X, key_padding_mask=key_padding_mask)

    print(res.shape)


if (__name__ == "__main__"):
    main()