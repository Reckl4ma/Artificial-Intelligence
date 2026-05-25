import BPETokenizer
import torch

class Embedding(torch.nn.Module):
    def __init__(self, tokenizer_path, embedding_dim):
        super().__init__()

        tokenizer = BPETokenizer.BPETokenizer()
        tokenizer.load(tokenizer_path)

        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer.token_to_id)
        self.embedding_dim = embedding_dim

        self.embedding_matrix = torch.nn.Parameter(torch.randn(self.vocab_size, self.embedding_dim) * 0.01)

    def get_vector(self, token_id):
        return self.embedding_matrix[token_id]
    
    def get_vectors(self, token_ids):
        token_ids = torch.tensor(token_ids, dtype=torch.long, device=self.embedding_matrix.device)
        return self.embedding_matrix[token_ids]
    
    def get_sinusoidal_positional_encoding(self, sequence_length):
        positional_encoding = torch.zeros((sequence_length, self.embedding_dim), device=self.embedding_matrix.device)

        for pos in range(sequence_length):
            for i in range(0, self.embedding_dim, 2):
                denominator = 10000 ** (i / self.embedding_dim)
                positional_encoding[pos, i] = torch.sin(torch.tensor(pos / denominator))

                if i + 1 < self.embedding_dim:
                    positional_encoding[pos, i + 1] = torch.cos(torch.tensor(pos / denominator))
        
        return positional_encoding

    def forward(self, token_ids):
        token_vectors = self.get_vectors(token_ids)
        position_vectors = self.get_sinusoidal_positional_encoding(len(token_ids))

        return token_vectors + position_vectors