import torch

class TransformerDecoderBlock(torch.nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.W_q = torch.nn.Parameter(torch.randn(embedding_dim, embedding_dim) * 0.01)
        self.W_k = torch.nn.Parameter(torch.randn(embedding_dim, embedding_dim) * 0.01)
        self.W_v = torch.nn.Parameter(torch.randn(embedding_dim, embedding_dim) * 0.01)

        self.gamma_1 = torch.nn.Parameter(torch.ones(embedding_dim))
        self.beta_1 = torch.nn.Parameter(torch.zeros(embedding_dim))
        self.gamma_2 = torch.nn.Parameter(torch.ones(embedding_dim))
        self.beta_2 = torch.nn.Parameter(torch.zeros(embedding_dim))

        self.epsilon = 1e-5

        self.W_1 = torch.nn.Parameter(torch.randn(embedding_dim, embedding_dim * 4) * 0.01)
        self.b_1 = torch.nn.Parameter(torch.zeros(embedding_dim * 4))
        self.W_2 = torch.nn.Parameter(torch.randn(embedding_dim * 4, embedding_dim) * 0.01)
        self.b_2 = torch.nn.Parameter(torch.zeros(embedding_dim))

    def create_qkv(self, X):
        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v
    
        return Q, K, V
    
    def compute_attention_scores(self, Q, K):
        scores = Q @ K.T
        return scores
    
    def scaling(self, scores):
        return scores / torch.sqrt(torch.tensor(self.embedding_dim, device=scores.device, dtype=scores.dtype))
    
    def causal_mask(self, scaling_scores):
        columns_length = scaling_scores.shape[0]

        mask = torch.triu(torch.ones((columns_length, columns_length), dtype=torch.bool, device=scaling_scores.device), diagonal=1)

        masked_scores = scaling_scores.masked_fill(mask, -torch.inf)

        return masked_scores
    
    def softmax(self, masked_scores):
        masked_scores = masked_scores - torch.max(masked_scores, dim=1, keepdim=True).values

        exp_x = torch.exp(masked_scores)
        sum_exp_x = torch.sum(exp_x, dim=1, keepdim=True)

        softmax = exp_x / sum_exp_x
        return softmax
    
    def create_z(self, softmax, V):
        Z = softmax @ V
        return Z
    
    def self_attention(self, X):
        Q, K, V = self.create_qkv(X)
        scores = self.compute_attention_scores(Q, K)
        scaling_scores = self.scaling(scores)
        masked_scores = self.causal_mask(scaling_scores)
        softmax = self.softmax(masked_scores)
        Z = self.create_z(softmax, V)
        return Z

    def residual_connection(self, X, Z):
        X_new = X + Z
        return X_new
    
    def layer_normalization(self, X, gamma, beta):
        mu = torch.mean(X, dim=1, keepdim=True)

        variance = torch.var(X, dim=1, keepdim=True, unbiased=False)

        X_hat = (X - mu) / torch.sqrt(variance + self.epsilon)

        Y = gamma * X_hat + beta
        return Y
    
    def gelu(self, X):
        return 0.5 * X * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi)) * (X + 0.044715 * torch.pow(X, 3))))

    def feed_forward(self, X):
        expansion = X @ self.W_1 + self.b_1
        activated = self.gelu(expansion)
        contraction = activated @ self.W_2 + self.b_2

        return contraction
    
    def forward(self, X):
        X_norm = self.layer_normalization(X, self.gamma_1, self.beta_1)

        Z = self.self_attention(X_norm)

        X1 = self.residual_connection(X, Z)

        X_norm_1 = self.layer_normalization(X1, self.gamma_2, self.beta_2)

        F = self.feed_forward(X_norm_1)

        X2 = self.residual_connection(X1, F)

        return X2
    
#=================================================================================================

    def preview_matrix(self, matrix, rows=6, cols=6, add_ellipsis=False):
        import math

        matrix = matrix.detach().cpu()
        result = []

        visible_rows = matrix[:rows]

        for row in visible_rows:
            values = []

            for x in row[:cols]:
                x = float(x)

                if math.isinf(x):
                    values.append("-inf" if x < 0 else "inf")
                elif math.isnan(x):
                    values.append("nan")
                else:
                    values.append(round(x, 4))

            if add_ellipsis and matrix.shape[1] > cols:
                values.append("...")

            result.append(values)

        if add_ellipsis and matrix.shape[0] > rows:
            result.append(["..."])

        return result

    def feed_forward_debug(self, X):
        debug = {}

        expansion = X @ self.W_1 + self.b_1
        activated = self.gelu(expansion)
        F = activated @ self.W_2 + self.b_2

        debug["expansion"] = self.preview_matrix(expansion, rows=6, cols=12)
        debug["activated"] = self.preview_matrix(activated, rows=6, cols=12)
        debug["F"] = self.preview_matrix(F, rows=6, cols=6)

        return F, debug

    def self_attention_debug(self, X):
        debug = {}

        Q, K, V = self.create_qkv(X)
        scores = self.compute_attention_scores(Q, K)
        scaling_scores = self.scaling(scores)
        masked_scores = self.causal_mask(scaling_scores)
        softmax = self.softmax(masked_scores)
        Z = self.create_z(softmax, V)

        debug["Q"] = self.preview_matrix(Q)
        debug["K"] = self.preview_matrix(K)
        debug["V"] = self.preview_matrix(V)

        debug["scores"] = self.preview_matrix(scores)
        debug["scaling"] = self.preview_matrix(scaling_scores)
        debug["causal_mask"] = self.preview_matrix(masked_scores)
        debug["softmax"] = self.preview_matrix(softmax)
        debug["Z"] = self.preview_matrix(Z)

        return Z, debug
    
    def forward_debug(self, X):
        debug = {}

        X_norm = self.layer_normalization(X, self.gamma_1, self.beta_1)

        Z, attention_debug = self.self_attention_debug(X_norm)

        X1 = self.residual_connection(X, Z)

        X_norm_1 = self.layer_normalization(X1, self.gamma_2, self.beta_2)

        F, feed_forward_debug = self.feed_forward_debug(X_norm_1)

        X2 = self.residual_connection(X1, F)

        debug["X"] = self.preview_matrix(X)
        debug["X_norm"] = self.preview_matrix(X_norm)

        debug["attention"] = attention_debug

        debug["X1"] = self.preview_matrix(X1)
        debug["X_norm_1"] = self.preview_matrix(X_norm_1)

        debug["feed_forward"] = feed_forward_debug

        debug["X2"] = self.preview_matrix(X2)

        return X2, debug