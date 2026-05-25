import torch

class LMHead(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, embedding):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding = embedding
        self.b_out = torch.nn.Parameter(torch.zeros(vocab_size))

    def output_layer(self, X):
        W_out = self.embedding.embedding_matrix.T
        logits = X @ W_out + self.b_out
        return logits
    
    def forward(self, X):
        return self.output_layer(X)