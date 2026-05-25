import torch
import random
import LanguageModel

class Trainer:
    def __init__(self, model):
        self.model = model
        self.learning_rate = 1e-3
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.corpus_token = []
        self.articles = []
    
    def prepare_data(self, token_ids):
        input_ids = token_ids[:-1]
        target_ids = token_ids[1:]

        return input_ids, target_ids
    
    def log_softmax(self, logits):
        logits = logits - torch.max(logits, dim=1, keepdim=True).values

        exp = torch.exp(logits)
        sum_exp = torch.sum(exp, dim=1, keepdim=True)
        
        log_sum_exp = torch.log(sum_exp)
        return logits - log_sum_exp

    def cross_entropy(self, logits, target_ids):
        log_probs = self.log_softmax(logits)

        target_log_probs = log_probs[torch.arange(len(target_ids), device=target_ids.device), target_ids]

        loss = -torch.mean(target_log_probs)

        return loss

    def train_step(self, context_length):
        input_ids, target_ids = self.sample_chunk(context_length)

        logits = self.model(input_ids)
        device = next(self.model.parameters()).device
        target_ids = torch.tensor(target_ids, dtype=torch.long, device=device)
        loss = self.cross_entropy(logits, target_ids)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
    
    def load_corpus_token(self, corpus_path):
        self.articles = []
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                article = line.strip()
                if not article:
                    continue

                ids = self.model.embedding.tokenizer.encode(article)
                self.articles.append(ids)

    def sample_chunk(self, context_length):
        article = random.choice(self.articles)

        if len(article) <= context_length + 1:
            chunk = article
        else:
            start = random.randint(0, len(article) - context_length - 1)
            chunk = article[start : start + context_length + 1]

        input_ids, target_ids = self.prepare_data(chunk)
        return input_ids, target_ids

    def train(self, corpus_path, context_length, steps):
        self.load_corpus_token(corpus_path)

        for step in range(steps):
            loss = self.train_step(context_length)

            if step == 1:
                print(f"step: {step} loss: {loss}")

            if step % 20 == 0:
                print(f"step: {step} loss: {loss}")

            if step % 100 == 0:
                self.save("model_checkpoint.pt")

    def save(self, path):
        checkpoint = {
            "model_state": self.model.state_dict(),
        }

        torch.save(checkpoint, path)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LanguageModel.LanguageModel("tokenizer.json", embedding_dim=384, num_layers=3)
    model.to(device)

    model.load("model_checkpoint.pt", device=device, strict=False)

    trainer = Trainer(model)
    trainer.train("ru_corpus.txt", context_length=96, steps=100000000)
    trainer.save("model_checkpoint.pt")