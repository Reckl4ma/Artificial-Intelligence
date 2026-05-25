#python -m pytest -v

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from BPETokenizer import BPETokenizer
from Embedding import Embedding
from Transformer import TransformerDecoderBlock
from LanguageModel import LanguageModel
from Trainer import Trainer
from GenerationStrategy import GreedyStrategy, SamplingStrategy

@pytest.fixture()
def trained_tokenizer(tmp_path):
    corpus_path = tmp_path / "test_corpus.txt"

    corpus_path.write_text(
        "\n".join([
            "кот кошка собака",
            "мама мыла раму",
            "Привет, мир!",
            "тест-слово 123",
            "rock'n'roll",
        ]),
        encoding="utf-8"
    )

    tokenizer = BPETokenizer()
    tokenizer.train(str(corpus_path), num_merges=50)

    return tokenizer


@pytest.fixture()
def tokenizer_json_path(tmp_path, trained_tokenizer):
    path = tmp_path / "tokenizer.json"
    trained_tokenizer.save(str(path))
    return path


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids):
        return torch.ones((len(input_ids), 5)) * self.weight


@pytest.mark.parametrize(
    "source_text, expected_text",
    [
        ("кот—собака", "кот-собака"),
        ("`Кошка`", "'Кошка'"),
        ("“Привет”", '"Привет"'),
    ]
)
def test_tokenizer_normalize_text_cases(source_text, expected_text):
    tokenizer = BPETokenizer()

    result = tokenizer.normalize_text(source_text)

    assert result == expected_text


@pytest.mark.parametrize(
    "source_text, expected_tokens",
    [
        ("Привет, мир!", ["Привет", ",", "мир", "!"]),
        ("тест-слово 123", ["тест-слово", "123"]),
        ("rock'n'roll...", ["rock'n'roll", "..."]),
    ]
)
def test_tokenizer_preprocess_text_cases(source_text, expected_tokens):
    tokenizer = BPETokenizer()

    result = tokenizer.preprocess_text(source_text)

    assert result == expected_tokens


@pytest.mark.parametrize(
    "source_text",
    [
        "кот",
        "Привет, мир!",
        "тест-слово 123",
    ]
)
def test_tokenizer_encode_decode_cases(trained_tokenizer, source_text):
    ids = trained_tokenizer.encode(source_text)
    decoded_text = trained_tokenizer.decode(ids)

    bos_id = trained_tokenizer.token_to_id["<BOS>"]
    eos_id = trained_tokenizer.token_to_id["<EOS>"]

    assert ids[0] == bos_id
    assert ids[-1] == eos_id
    assert decoded_text == trained_tokenizer.normalize_text(source_text)


@pytest.mark.parametrize(
    "source_text",
    [
        "мама мыла раму",
        "кошка!",
        "rock'n'roll",
    ]
)
def test_tokenizer_save_load_cases(tmp_path, trained_tokenizer, source_text):
    path = tmp_path / "tokenizer.json"

    trained_tokenizer.save(str(path))

    loaded_tokenizer = BPETokenizer()
    loaded_tokenizer.load(str(path))

    assert loaded_tokenizer.encode(source_text) == trained_tokenizer.encode(source_text)
    assert loaded_tokenizer.decode(loaded_tokenizer.encode(source_text)) == trained_tokenizer.decode(trained_tokenizer.encode(source_text))


@pytest.mark.parametrize(
    "source_text",
    [
        "кот",
        "мама мыла",
        "Привет, мир!",
    ]
)
def test_embedding_cases(tokenizer_json_path, source_text):
    embedding = Embedding(str(tokenizer_json_path), embedding_dim=8)

    token_ids = embedding.tokenizer.encode(source_text)

    token_vectors = embedding.get_vectors(token_ids)
    position_vectors = embedding.get_sinusoidal_positional_encoding(len(token_ids))
    result = embedding(token_ids)

    assert token_vectors.shape == (len(token_ids), 8)
    assert position_vectors.shape == (len(token_ids), 8)
    assert result.shape == (len(token_ids), 8)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize(
    "sequence_length",
    [
        1,
        3,
        5,
    ]
)
def test_transformer_decoder_block_cases(sequence_length):
    embedding_dim = 8
    block = TransformerDecoderBlock(embedding_dim)

    X = torch.randn(sequence_length, embedding_dim)

    result = block(X)

    assert result.shape == (sequence_length, embedding_dim)
    assert torch.isfinite(result).all()

    scores = torch.zeros((sequence_length, sequence_length))
    masked_scores = block.causal_mask(scores)

    assert masked_scores.shape == (sequence_length, sequence_length)
    assert torch.isfinite(torch.diag(masked_scores)).all()

    if sequence_length > 1:
        assert torch.isinf(masked_scores[0, 1])


@pytest.mark.parametrize(
    "source_text",
    [
        "кот",
        "мама мыла",
        "Привет, мир!",
    ]
)
def test_language_model_and_lm_head_cases(tokenizer_json_path, source_text):
    model = LanguageModel(
        str(tokenizer_json_path),
        embedding_dim=8,
        num_layers=1
    )

    token_ids = model.embedding.tokenizer.encode(source_text)

    logits = model(token_ids)

    assert logits.shape[0] == len(token_ids)
    assert logits.shape[1] == model.embedding.vocab_size
    assert torch.isfinite(logits).all()

    debug_data = model.generate_debug(
        source_text,
        max_token=2,
        temperature=1.0
    )

    assert "answer" in debug_data
    assert "tokens" in debug_data
    assert "token_ids" in debug_data
    assert "transformer" in debug_data
    assert "sampling" in debug_data


@pytest.mark.parametrize(
    "token_ids, logits, target_ids",
    [
        (
            [1, 2, 3, 4],
            torch.tensor([
                [3.0, 1.0, 0.0, 0.5],
                [0.1, 2.0, 0.2, 0.3],
                [0.0, 0.2, 4.0, 0.1],
            ]),
            torch.tensor([0, 1, 2])
        ),
        (
            [5, 6, 7],
            torch.tensor([
                [0.2, 0.3, 2.5],
                [3.0, 0.1, 0.2],
            ]),
            torch.tensor([2, 0])
        ),
        (
            [9, 8, 7, 6, 5],
            torch.tensor([
                [0.1, 1.5, 0.2, 0.3, 0.4],
                [0.2, 1.2, 0.1, 0.0, 0.3],
                [0.1, 0.2, 0.3, 2.0, 0.4],
                [0.4, 0.3, 0.2, 0.1, 1.7],
            ]),
            torch.tensor([1, 1, 3, 4])
        ),
    ]
)
def test_trainer_cases(token_ids, logits, target_ids):
    trainer = Trainer(DummyModel())

    input_ids, prepared_target_ids = trainer.prepare_data(token_ids)

    assert input_ids == token_ids[:-1]
    assert prepared_target_ids == token_ids[1:]

    log_probs = trainer.log_softmax(logits)
    probs = torch.exp(log_probs)

    assert torch.allclose(
        probs.sum(dim=1),
        torch.ones(logits.shape[0]),
        atol=1e-5
    )

    loss = trainer.cross_entropy(logits, target_ids)

    assert torch.isfinite(loss)
    assert loss.item() >= 0

@pytest.mark.parametrize(
    "strategy, probabilities, expected_result",
    [
        (
            GreedyStrategy(),
            torch.tensor([0.1, 0.7, 0.2]),
            1
        ),
        (
            GreedyStrategy(),
            torch.tensor([0.8, 0.1, 0.1]),
            0
        ),
        (
            SamplingStrategy(),
            torch.tensor([0.0, 1.0, 0.0]),
            1
        ),
    ]
)
def test_generation_strategy_cases(strategy, probabilities, expected_result):
    result = strategy.select_token(probabilities)

    assert result == expected_result
    assert strategy.get_name() in ["greedy", "sampling"]