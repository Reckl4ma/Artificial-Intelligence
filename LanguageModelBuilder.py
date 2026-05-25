import LanguageModel


class LanguageModelBuilder:
    def __init__(self):
        self.tokenizer_path = "tokenizer.json"
        self.embedding_dim = 384
        self.num_layers = 3

    def set_tokenizer_path(self, tokenizer_path):
        self.tokenizer_path = tokenizer_path
        return self

    def set_embedding_dim(self, embedding_dim):
        self.embedding_dim = embedding_dim
        return self

    def set_num_layers(self, num_layers):
        self.num_layers = num_layers
        return self

    def build(self):
        return LanguageModel.LanguageModel(
            self.tokenizer_path,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers
        )