import unicodedata
import re
from collections import Counter, defaultdict
import json

class BPETokenizer:
    def __init__(self):
        self.end_of_word = "</w>"
        self.continuation_suffix = "@@"

        self.word_freqs = {}
        self.splits = {}
        self.merges = []
        self.merge_ranks = {}
        self.token_to_id = {}
        self.id_to_token = {}
        
        self.pair_to_words = defaultdict(set)
        self.pair_freqs = defaultdict(int)

        self.alphabet = set()
        self.vocabular = set()

        self.encode_cache = {}

#============================================

        self.punctuation_tokens = [
            ".", ",", "!", "?", ":", ";",
            "(", ")", "[", "]", "{", "}",
            '"', "'", "-", "«", "»", "%",
            "...", "@", "#", "&", "/"
        ]

        escaped_punctuation = sorted(
            (re.escape(token) for token in self.punctuation_tokens),
            key=len,
            reverse=True
        )

        punctuation_pattern = "|".join(escaped_punctuation)

        self.token_pattern = re.compile(
            rf"[a-zA-Zа-яА-ЯёЁ0-9]+(?:[-'][a-zA-Zа-яА-ЯёЁ0-9]+)*|{punctuation_pattern}"
        )

#============================================

    def normalize_text(self, text):
        if not isinstance(text, str):
            raise TypeError("Текст должен иметь формат string")
        
        text = unicodedata.normalize("NFKC", text)

        replacements = {
            "—": "-",
            "–": "-",
            "−": "-",
            "‑": "-",
            "‒": "-",
            "‘": "'",
            "’": "'",
            "‚": "'",
            "`": "'",
            "´": "'",
            "“": '"',
            "”": '"',
            "„": '"',
        }

        for key, value in replacements.items():
            text = text.replace(key, value)
        
        return text
    
    def preprocess_text(self, text):
        text = self.normalize_text(text)
        return self.token_pattern.findall(text)
    
    def word_to_symbols(self, word):
        if (not word):
            return (self.end_of_word,)
        
        if (word in self.punctuation_tokens):
            return (word, self.end_of_word)
        
        return tuple(list(word) + [self.end_of_word])
    
    def build_word_frequencies(self, corpus):
        counter = Counter()

        for text in corpus:
            units = self.preprocess_text(text)
            counter.update(units)

        self.word_freqs = dict(counter)
        return self.word_freqs

    def build_initial_splits(self):
        splits = {}
        alphabet = set("abcdefghijklmnopqrstuvwxyzабвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789-'")

        for word in self.word_freqs:
            symbols = self.word_to_symbols(word)
            splits[word] = symbols

            for symbol in symbols:
                if symbol != self.end_of_word:
                    alphabet.add(symbol)
        
        self.splits = splits
        self.alphabet = alphabet

        return self.splits
    
    def build_pair_frequencies(self):
        self.pair_freqs.clear()

        for word, freq in self.word_freqs.items():
            symbols = self.splits[word]
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                self.pair_freqs[pair] += freq
        
    def find_best_pair(self):
        if not self.pair_freqs:
            return None
        
        best_pair = min(self.pair_freqs, key=lambda pair: (-self.pair_freqs[pair], pair[0], pair[1]))

        return best_pair

    def apply_merge_to_symbols(self, symbols, pair):
        a, b = pair
        new_symbols = []

        i = 0
        while i < len(symbols):
            if (i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b):
                new_symbols.append(a + b)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        
        return tuple(new_symbols)
    
    def merge_pair(self, pair):
        affected_words = set(self.pair_to_words.get(pair, set()))

        for word in affected_words:
            old_symbols = self.splits[word]
            self.splits[word] = self.apply_merge_to_symbols(self.splits[word], pair)

            for i in range(len(old_symbols) - 1):
                pair_splits = (old_symbols[i], old_symbols[i + 1])
                self.pair_to_words[pair_splits].discard(word)

                self.pair_freqs[pair_splits] -= self.word_freqs[word]

                if not self.pair_to_words.get(pair_splits):
                    self.pair_to_words.pop(pair_splits, None)

                if self.pair_freqs.get(pair_splits) <= 0:
                    self.pair_freqs.pop(pair_splits, None)

            symbols = self.splits[word]
            for i in range(len(symbols) - 1):
                pair_splits = (symbols[i], symbols[i + 1])
                self.pair_to_words[pair_splits].add(word)

                self.pair_freqs[pair_splits] += self.word_freqs[word]

    def reset_training_state(self):
        self.word_freqs = {}
        self.splits = {}
        self.merges = []
        self.merge_ranks = {}
        self.token_to_id = {}
        self.id_to_token = {}
        self.pair_to_words = defaultdict(set)
        self.pair_freqs = defaultdict(int)

    def strip_end_of_word(self, token):
        if token.endswith(self.end_of_word):
            return token[: -len(self.end_of_word)]
        return token

    def build_vocabulary(self):
        pieces = set()

        for symbol in self.alphabet:
            pieces.add(symbol)
            pieces.add(symbol.upper())

        for punctuation in self.punctuation_tokens:
            pieces.add(punctuation)

        for symbols in self.splits.values():
            for token in symbols:
                cleaned = self.strip_end_of_word(token)
                if cleaned:
                    pieces.add(cleaned)

        for left, right in self.merges:
            merged = left + right
            cleaned = self.strip_end_of_word(merged)
            pieces.add(cleaned)

            left_cleaned = self.strip_end_of_word(left)
            if left_cleaned:
                pieces.add(left_cleaned)

            right_cleaned = self.strip_end_of_word(right)
            if right_cleaned:
                pieces.add(right_cleaned)

        vocabular = set()

        vocabular.add("<UNK>")
        vocabular.add("<BOS>")
        vocabular.add("<EOS>")

        for piece in pieces:
            vocabular.add(piece)
            vocabular.add(piece + self.continuation_suffix)

        self.vocabular = vocabular
        sorted_vocabular = sorted(vocabular)
        
        for index, token in enumerate(sorted_vocabular):
            self.token_to_id[token] = index
            self.id_to_token[index] = token
            
    def train(self, corpus, num_merges):
        if num_merges < 0:
            raise ValueError("num_merges должен быть неотрицательным")
        
        with open(corpus, "r", encoding="utf-8") as f:
            corpus_list = [line.strip() for line in f if line.strip()]

        if not corpus_list:
            raise ValueError("Корпус пуст")

        self.reset_training_state()

        self.build_word_frequencies(corpus_list)

        if not self.word_freqs:
            raise ValueError("После предобработки корпус оказался пустым")

        self.build_initial_splits()
        self.build_pair_to_words()
        self.build_pair_frequencies()

        for _ in range(num_merges):
            best_pair = self.find_best_pair()

            if best_pair is None:
                break
            
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1

            self.merge_pair(best_pair)
        
        self.build_vocabulary()

    def find_best_pair_in_symbols(self, symbols):
        best_pair = None
        best_rank = float("inf")

        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            rank = self.merge_ranks.get(pair)

            if rank is not None and rank < best_rank:
                best_pair = pair
                best_rank = rank
            
        return best_pair

    def symbols_to_public_tokens(self, symbols):
        if not symbols:
            return []
        
        processed = []

        for token in symbols:
            if token == self.end_of_word:
                break

            if token.endswith(self.end_of_word):
                processed.append(token[: -len(self.end_of_word)])
                break

            processed.append(token)

        processed = [token for token in processed if token]

        public_tokens = []

        for index, token in enumerate(processed):
            if index < len(processed) - 1:
                public_tokens.append(token + self.continuation_suffix)
            else:
                public_tokens.append(token)
        
        return public_tokens

    def tokenize_word(self, word):
        cached = self.encode_cache.get(word)
        if cached is not None:
            return list(cached)
        
        symbols = self.word_to_symbols(word)

        while True:
            best_pair = self.find_best_pair_in_symbols(symbols)

            if best_pair is None:
                break

            symbols = self.apply_merge_to_symbols(symbols, best_pair)

        public_token = self.symbols_to_public_tokens(symbols)
        self.encode_cache[word] = tuple(public_token)

        return public_token
        
    def tokenize(self, text):
        units = self.preprocess_text(text)

        results_tokens = []

        for unit in units:
            results_tokens.extend(self.tokenize_word(unit))

        return results_tokens
    
    def encode(self, text):
        tokens = self.tokenize(text)

        tokens = ["<BOS>"] + tokens + ["<EOS>"]

        unk_id = self.token_to_id["<UNK>"]

        return[self.token_to_id.get(token, unk_id) for token in tokens]
    
    def join_units(self, units):
        no_space_before = {".", ",", "!", "?", ":", ";", ")", "]", "}", "%", "»"}
        no_space_after = {"(", "[", "{", "«"}

        if not units:
            return ""

        text = ""
        quote_state = {'"': True, "'": True}
        just_opened_quote = False

        for unit in units:
            if not text:
                text = unit
                if unit in quote_state:
                    quote_state[unit] = False
                    just_opened_quote = True
                else:
                    just_opened_quote = False
                continue

            if unit in quote_state:
                is_open = quote_state[unit]
                if is_open:
                    if text[-1] in no_space_after or any(text.endswith(token) for token in no_space_after):
                        text += unit
                    else:
                        text += " " + unit
                    quote_state[unit] = False
                    just_opened_quote = True
                else:
                    text += unit
                    quote_state[unit] = True
                    just_opened_quote = False
                continue

            if unit in no_space_before:
                text += unit
            elif just_opened_quote:
                text += unit
            elif text[-1] in no_space_after or any(text.endswith(token) for token in no_space_after):
                text += unit
            else:
                text += " " + unit

            just_opened_quote = False

        return text

    def decode(self, ids):
        tokens = []

        for id in ids:
            tokens.append(self.id_to_token.get(id, "<UNK>"))

        units = []
        current_word = ""

        for token in tokens:
            if token == "<BOS>" or token == "<EOS>":
                continue

            if token == "<UNK>":
                if current_word:
                    units.append(current_word)
                    current_word = ""
                units.append("<UNK>")
                continue

            if token.endswith(self.continuation_suffix):
                current_word += token[: -len(self.continuation_suffix)]
                continue

            current_word += token

            if current_word:
                units.append(current_word)
            current_word = ""

        if current_word:
            units.append(current_word)

        return self.join_units(units)
    
    def save(self, path):
        data = {
            "end_of_word": self.end_of_word,
            "continuation_suffix": self.continuation_suffix,

            "merges": self.merges,
            "merge_ranks": [
                {"pair": list(pair), "rank": rank}
                for pair, rank in self.merge_ranks.items()
            ],

            "token_to_id": self.token_to_id,
            "id_to_token": self.id_to_token,

            "alphabet": list(self.alphabet),
            "vocabular": list(self.vocabular),

            "pair_to_words": [
                {"pair": list(pair), "words": list(words)}
                for pair, words in self.pair_to_words.items()
            ],

            "pair_freqs": [
                {"pair": list(pair), "freq": freq}
                for pair, freq in self.pair_freqs.items()
            ]
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.end_of_word = data["end_of_word"]
        self.continuation_suffix = data["continuation_suffix"]

        self.merges = [tuple(pair) for pair in data["merges"]]

        self.merge_ranks = {
            tuple(item["pair"]): item["rank"]
            for item in data["merge_ranks"]
        }

        self.token_to_id = {k: int(v) for k, v in data["token_to_id"].items()}
        self.id_to_token = {int(k): v for k, v in data["id_to_token"].items()}

        self.alphabet = set(data["alphabet"])
        self.vocabular = set(data["vocabular"])

        self.pair_to_words = defaultdict(
            set,
            {
                tuple(item["pair"]): set(item["words"])
                for item in data["pair_to_words"]
            }
        )

        self.pair_freqs = defaultdict(
            int,
            {
                tuple(item["pair"]): int(item["freq"])
                for item in data["pair_freqs"]
            }
        )

        self.encode_cache = {}

    def build_pair_to_words(self):
        self.pair_to_words.clear()

        for word, symbols in self.splits.items():
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                self.pair_to_words[pair].add(word)

if __name__ == "__main__":
    tokenizer = BPETokenizer()
    tokenizer.train("ru_corpus.txt", 15000)
    tokenizer.save("tokenizer1.json")