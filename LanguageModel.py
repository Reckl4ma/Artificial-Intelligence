import torch
import Embedding
import Transformer
import LMHead
from GenerationStrategy import SamplingStrategy

class LanguageModel(torch.nn.Module):
    def __init__(self, tokenizer_path, embedding_dim, num_layers):
        super().__init__()

        self.embedding = Embedding.Embedding(tokenizer_path, embedding_dim)
        self.transformer_blocks = torch.nn.ModuleList([Transformer.TransformerDecoderBlock(embedding_dim) for _ in range(num_layers)])
        
        self.lm_head = LMHead.LMHead(embedding_dim, self.embedding.vocab_size, self.embedding)

    def forward(self, token_ids):
        X = self.embedding(token_ids)

        for transformer_block in self.transformer_blocks:
            X = transformer_block(X)

        logits = self.lm_head(X)

        return logits
    
    def load(self, path, device, strict):
        checkpoint = torch.load(path, map_location=device)

        self.load_state_dict(checkpoint["model_state"], strict=strict)

        return checkpoint

    def generate(self, text, max_token, temperature, strategy=None):
        if strategy is None:
            strategy = SamplingStrategy()

        token_ids = self.embedding.tokenizer.encode(text)
        eos_id = self.embedding.tokenizer.token_to_id.get("<EOS>")

        if eos_id is not None and token_ids[-1] == eos_id:
            token_ids = token_ids[:-1]

        with torch.no_grad():
            for _ in range(max_token):
                logits = self(token_ids)

                last_logit = logits[-1] / temperature
                probabilities = torch.softmax(last_logit, dim=0)

                next_token_id = strategy.select_token(probabilities)
                token_ids.append(next_token_id)

                if eos_id is not None and next_token_id == eos_id:
                    break
        
        return self.embedding.tokenizer.decode(token_ids)

#================================================================================================

    def preview_vector(self, vector, limit=6, digits=4):
        vector = vector.detach().cpu()
        values = vector[:limit].tolist()
        values = [round(float(x), digits) for x in values]
        return values + ["..."]
        
    def preview_matrix(self, matrix, rows=4, cols=6):
        import math

        matrix = matrix.detach().cpu()
        result = []

        for row in matrix[:rows]:
            values = []

            for x in row[:cols]:
                x = float(x)

                if math.isinf(x):
                    values.append("-inf" if x < 0 else "inf")
                elif math.isnan(x):
                    values.append("nan")
                else:
                    values.append(round(x, 4))

            values.append("...")
            result.append(values)

        return result

    def generate_debug(self, text, max_token, temperature, strategy=None):
        if strategy is None:
            strategy = SamplingStrategy()

        token_ids = self.embedding.tokenizer.encode(text)

        eos_id = self.embedding.tokenizer.token_to_id.get("<EOS>")
        if eos_id is not None and len(token_ids) > 0 and token_ids[-1] == eos_id:
            token_ids = token_ids[:-1]

        tokens = [
            self.embedding.tokenizer.id_to_token.get(token_id, "<UNK>")
            for token_id in token_ids
        ]

        token_vectors = self.embedding.get_vectors(token_ids)
        position_vectors = self.embedding.get_sinusoidal_positional_encoding(len(token_ids))
        X = token_vectors + position_vectors

        token_embedding_vectors = []
        positional_encoding_vectors = []
        input_vectors = []

        for token, token_id, token_vector, position_vector, input_vector in zip(
            tokens,
            token_ids,
            token_vectors,
            position_vectors,
            X
        ):
            token_embedding_vectors.append({
                "token": token,
                "id": token_id,
                "vector": self.preview_vector(token_vector)
            })

            positional_encoding_vectors.append({
                "token": token,
                "id": token_id,
                "position_vector": self.preview_vector(position_vector)
            })

            input_vectors.append({
                "token": token,
                "id": token_id,
                "input_vector": self.preview_vector(input_vector)
            })

        transformer_debug = []
        hidden_states = X

        with torch.no_grad():
            for layer_index, transformer_block in enumerate(self.transformer_blocks):
                hidden_states, layer_debug = transformer_block.forward_debug(hidden_states)

                transformer_debug.append({
                    "layer": layer_index + 1,
                    "X": layer_debug["X"],
                    "X_norm": layer_debug["X_norm"],

                    "attention": layer_debug["attention"],

                    "X1": layer_debug["X1"],
                    "X_norm_1": layer_debug["X_norm_1"],

                    "feed_forward": layer_debug["feed_forward"],

                    "X2": layer_debug["X2"]
                })

            logits = self.lm_head(hidden_states)

            last_logit = logits[-1] / temperature

            probabilities = torch.softmax(last_logit, dim=0)

            top_k = min(8, probabilities.shape[0])
            top_probs, top_ids = torch.topk(probabilities, k=top_k)

            top_next_tokens = []

            for prob, token_id_tensor in zip(top_probs, top_ids):
                token_id = int(token_id_tensor.item())
                token = self.embedding.tokenizer.id_to_token.get(token_id, "<UNK>")

                top_next_tokens.append({
                    "token": token,
                    "id": token_id,
                    "probability": round(float(prob.detach().cpu().item()), 6),
                    "percent": round(float(prob.detach().cpu().item()) * 100, 4),
                    "logit": round(float(last_logit[token_id].detach().cpu().item()), 4)
                })
                
            generated_ids = list(token_ids)

            if max_token > 0:
                next_token_id = strategy.select_token(probabilities)
                generated_ids.append(next_token_id)

                if eos_id is None or next_token_id != eos_id:
                    for _ in range(max_token - 1):
                        next_logits = self(generated_ids)
                        next_last_logit = next_logits[-1] / temperature
                        next_probabilities = torch.softmax(next_last_logit, dim=0)

                        next_token_id = strategy.select_token(next_probabilities)
                        generated_ids.append(next_token_id)

                        if eos_id is not None and next_token_id == eos_id:
                            break

            answer = self.embedding.tokenizer.decode(generated_ids)

        return {
            "answer": answer,
            "tokens": tokens,
            "token_ids": token_ids,
            "vectors": token_embedding_vectors,
            "positional_encoding": positional_encoding_vectors,
            "input_vectors": input_vectors,
            "transformer": transformer_debug,

            "lm_head": {
                "logits": self.preview_matrix(logits, rows=6, cols=6)
            },

            "sampling": {
                "strategy": strategy.get_name(),
                "last_logit": self.preview_vector(last_logit, limit=12, digits=4),
                "probabilities": self.preview_vector(probabilities, limit=12, digits=6),
                "top_next_tokens": top_next_tokens
            }
        }
#================================================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LanguageModel("tokenizer.json", embedding_dim=384, num_layers=3)
    model.load("model_checkpoint.pt", device, False)
    model.to(device)

    while(True):
        text = input(">> ")

        if text.lower() in ["exit"]:
            break

        result = model.generate(text, 20, 1)

        print(result)