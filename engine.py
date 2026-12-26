import os
import re
import time
import pickle
import zipfile
import tempfile
import h5py
import numpy as np
import pandas as pd


class _StubTokenizer:
    """Lightweight placeholder so Keras tokenizer.pkl loads without importing TensorFlow."""


class _TokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if "tokenizer" in module.lower() or name == "Tokenizer":
            return _StubTokenizer
        return super().find_class(module, name)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


def _clean_quote_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    # Remove wrapping curly or straight quotation marks
    cleaned = cleaned.strip('“”"\'')
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _clean_author(author: str) -> str:
    if not isinstance(author, str) or not author.strip():
        return "Unknown"
    cleaned = author.strip().strip(",").strip()
    return cleaned if cleaned else "Unknown"


class WisdomWordsEngine:
    """
    Ultra-fast pure-NumPy inference engine executing the exact trained weights
    from lstm_model.keras (Embedding -> LSTM -> Dense softmax).

    Precomputes the pre-padding hidden/cell state cache (mask_zero=False) once
    at startup so real-time predictions match pad_sequences(..., padding='pre')
    to float32 precision in < 1 ms per keystroke.
    """

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.keras_path = os.path.join(base_dir, "lstm_model.keras")
        self.h5_path = os.path.join(base_dir, "lstm_model.h5")
        self.tokenizer_path = os.path.join(base_dir, "tokenizer.pkl")
        self.max_len_path = os.path.join(base_dir, "max_len.pkl")
        self.dataset_path = os.path.join(base_dir, "quote_dataset.csv")

        t0 = time.perf_counter()
        self._load_metadata()
        self._load_weights()
        self._build_pad_cache()
        self._load_quotes()
        self.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)

    def _load_metadata(self):
        with open(self.max_len_path, "rb") as f:
            self.max_len = int(pickle.load(f))

        with open(self.tokenizer_path, "rb") as f:
            tok = _TokenizerUnpickler(f).load()

        self.num_words = int(tok.num_words) if tok.num_words else 10000
        self.filters = getattr(tok, "filters", '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
        self.split = getattr(tok, "split", " ")
        self.lower = getattr(tok, "lower", True)
        self.word_index = dict(tok.word_index)
        self.index_to_word = {
            int(idx): word
            for word, idx in self.word_index.items()
            if 1 <= int(idx) < self.num_words
        }
        # Prebuild translation table matching Keras Tokenizer.text_to_word_sequence
        self._translate_map = str.maketrans(
            self.filters, self.split * len(self.filters)
        )
        self._valid_words_sorted = sorted(
            w for w, i in self.word_index.items() if 1 <= i < self.num_words
        )

    def _extract_weights_from_h5(self, f: h5py.File):
        # Support both Keras 3 (.keras/model.weights.h5) and legacy .h5 layouts
        if "layers/embedding/vars/0" in f:
            emb = f["layers/embedding/vars/0"][:]
            lstm_w = f["layers/lstm/cell/vars/0"][:]
            lstm_u = f["layers/lstm/cell/vars/1"][:]
            lstm_b = f["layers/lstm/cell/vars/2"][:]
            dense_w = f["layers/dense/vars/0"][:]
            dense_b = f["layers/dense/vars/1"][:]
        else:
            datasets = {}

            def _collect(name, obj):
                if isinstance(obj, h5py.Dataset):
                    datasets[name] = obj[:]

            f.visititems(_collect)
            emb = next(v for k, v in datasets.items() if "embedding" in k and v.ndim == 2)
            dense_w = next(v for k, v in datasets.items() if "dense" in k and v.ndim == 2)
            dense_b = next(v for k, v in datasets.items() if "dense" in k and v.ndim == 1)
            lstm_w = next(
                v for k, v in datasets.items() if "lstm" in k and "kernel" in k and "recurrent" not in k
            )
            lstm_u = next(v for k, v in datasets.items() if "lstm" in k and "recurrent" in k)
            lstm_b = next(v for k, v in datasets.items() if "lstm" in k and "bias" in k)

        return (
            emb.astype(np.float32),
            lstm_w.astype(np.float32),
            lstm_u.astype(np.float32),
            lstm_b.astype(np.float32),
            dense_w.astype(np.float32),
            dense_b.astype(np.float32),
        )

    def _load_weights(self):
        if os.path.exists(self.keras_path):
            with zipfile.ZipFile(self.keras_path, "r") as zf:
                raw_h5 = zf.read("model.weights.h5")
            with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
                tmp.write(raw_h5)
                tmp_path = tmp.name
            try:
                with h5py.File(tmp_path, "r") as f:
                    (
                        self.embedding,
                        self.lstm_w,
                        self.lstm_u,
                        self.lstm_b,
                        self.dense_w,
                        self.dense_b,
                    ) = self._extract_weights_from_h5(f)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            self.model_file = "lstm_model.keras"
        elif os.path.exists(self.h5_path):
            with h5py.File(self.h5_path, "r") as f:
                (
                    self.embedding,
                    self.lstm_w,
                    self.lstm_u,
                    self.lstm_b,
                    self.dense_w,
                    self.dense_b,
                ) = self._extract_weights_from_h5(f)
            self.model_file = "lstm_model.h5"
        else:
            raise FileNotFoundError("Could not find lstm_model.keras or lstm_model.h5")

        self.vocab_size, self.embedding_dim = self.embedding.shape
        self.lstm_units = self.lstm_u.shape[0]
        # Precompute projection of pad token embedding (id=0) for ultra-fast cache build
        self._pad_x_proj = self.embedding[0] @ self.lstm_w + self.lstm_b

    def _lstm_step(self, x_vec: np.ndarray, h: np.ndarray, c: np.ndarray):
        u = self.lstm_units
        z = x_vec @ self.lstm_w + h @ self.lstm_u + self.lstm_b
        i = _sigmoid(z[:u])
        f = _sigmoid(z[u : 2 * u])
        g = np.tanh(z[2 * u : 3 * u])
        o = _sigmoid(z[3 * u :])
        c_next = f * c + i * g
        h_next = o * np.tanh(c_next)
        return h_next, c_next

    def _build_pad_cache(self):
        u = self.lstm_units
        h = np.zeros(u, dtype=np.float32)
        c = np.zeros(u, dtype=np.float32)
        self._pad_h = np.zeros((self.max_len + 1, u), dtype=np.float32)
        self._pad_c = np.zeros((self.max_len + 1, u), dtype=np.float32)
        for step in range(1, self.max_len + 1):
            z = self._pad_x_proj + h @ self.lstm_u
            i = _sigmoid(z[:u])
            f = _sigmoid(z[u : 2 * u])
            g = np.tanh(z[2 * u : 3 * u])
            o = _sigmoid(z[3 * u :])
            c = f * c + i * g
            h = o * np.tanh(c)
            self._pad_h[step] = h
            self._pad_c[step] = c

    def _load_quotes(self):
        df = pd.read_csv(self.dataset_path)
        quotes = []
        author_counts = {}
        for _, row in df.iterrows():
            q = _clean_quote_text(row.get("quote", ""))
            if not q:
                continue
            a = _clean_author(row.get("Author", ""))
            quotes.append({"quote": q, "author": a})
            author_counts[a] = author_counts.get(a, 0) + 1
        self.quotes = quotes
        self.top_authors = sorted(
            author_counts.items(), key=lambda x: x[1], reverse=True
        )[:25]
        self.author_count = len(author_counts)

    def tokenize_words(self, text: str) -> list[str]:
        if not text:
            return []
        s = text.lower() if self.lower else text
        # Normalize curly quotes & apostrophes so contractions match cleanly
        s = s.replace("“", " ").replace("”", " ").replace("’", "'").replace("‘", "'")
        s = s.translate(self._translate_map)
        return [w for w in s.split(self.split) if w]

    def text_to_sequence(self, text: str) -> list[int]:
        words = self.tokenize_words(text)
        seq = []
        for w in words:
            idx = self.word_index.get(w)
            if idx is not None and 1 <= idx < self.num_words:
                seq.append(idx)
        return seq

    def forward_logits(self, seq: list[int]) -> np.ndarray:
        if len(seq) > self.max_len:
            seq = seq[-self.max_len :]
        pad_len = self.max_len - len(seq)
        h = self._pad_h[pad_len].copy()
        c = self._pad_c[pad_len].copy()
        for token_id in seq:
            h, c = self._lstm_step(self.embedding[token_id], h, c)
        return h @ self.dense_w + self.dense_b

    def predict_probs(self, seq: list[int]) -> np.ndarray:
        logits = self.forward_logits(seq)
        probs = _softmax(logits)
        # Never recommend padding index 0
        probs[0] = 0.0
        total = np.sum(probs)
        if total > 0:
            probs /= total
        return probs

    def predict_top_k(self, text: str, k: int = 5) -> dict:
        t0 = time.perf_counter()
        raw = text or ""
        trailing_space = raw.endswith(" ")
        words = self.tokenize_words(raw)

        if not words:
            # Helpful starter suggestions when input is empty
            return {
                "input": raw,
                "mode": "empty",
                "suggestions": [],
                "partial_word": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        last_word = words[-1]
        last_idx = self.word_index.get(last_word)
        is_known_last = last_idx is not None and 1 <= last_idx < self.num_words

        # Case 1: User is mid-typing a partial word (not ending in space and not in vocab)
        if not trailing_space and not is_known_last:
            prefix_candidates = [
                (w, self.word_index[w])
                for w in self._valid_words_sorted
                if w.startswith(last_word)
            ]
            context_seq = self.text_to_sequence(" ".join(words[:-1]))
            if prefix_candidates:
                if context_seq:
                    probs = self.predict_probs(context_seq)
                    scored = sorted(
                        [(w, float(probs[idx])) for w, idx in prefix_candidates],
                        key=lambda x: x[1],
                        reverse=True,
                    )[:k]
                else:
                    # Rank by corpus frequency order (lower word_index = more frequent)
                    prefix_candidates.sort(key=lambda x: x[1])
                    scored = [(w, 1.0 / (rank + 1)) for rank, (w, _) in enumerate(prefix_candidates[:k])]
                # Normalize display confidence nicely for partial completions
                max_p = max(p for _, p in scored) if scored else 1.0
                suggestions = [
                    {
                        "word": w,
                        "confidence": round(max(min((p / max_p) * 96.0, 99.4), 12.0) if not context_seq else p * 100.0, 1),
                        "raw_prob": round(p, 5),
                        "is_completion": True,
                    }
                    for w, p in scored
                ]
                if context_seq and max(s["confidence"] for s in suggestions) < 1.0:
                    for rank, s in enumerate(suggestions):
                        s["confidence"] = round(max(s["raw_prob"] * 100.0, 0.1), 1)
                return {
                    "input": raw,
                    "mode": "completion",
                    "partial_word": last_word,
                    "suggestions": suggestions,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

        seq = self.text_to_sequence(raw)
        if not seq:
            return {
                "input": raw,
                "mode": "unknown",
                "partial_word": None,
                "suggestions": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        probs = self.predict_probs(seq)
        top_indices = np.argpartition(probs, -k)[-k:]
        top_indices = top_indices[np.argsort(probs[top_indices])[::-1]]

        suggestions = []
        for idx in top_indices:
            w = self.index_to_word.get(int(idx), "")
            if not w:
                continue
            p = float(probs[idx])
            suggestions.append(
                {
                    "word": w,
                    "confidence": round(p * 100.0, 1),
                    "raw_prob": round(p, 5),
                    "is_completion": False,
                }
            )

        return {
            "input": raw,
            "mode": "next_word",
            "partial_word": None,
            "suggestions": suggestions,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def generate_quote(
        self,
        seed_text: str,
        n_words: int = 18,
        temperature: float = 0.0,
        repetition_penalty: float = 1.18,
        top_k: int = 25,
    ) -> dict:
        t0 = time.perf_counter()
        seed = (seed_text or "").strip()
        if not seed:
            seed = "wisdom is"

        n_words = max(3, min(int(n_words), 45))
        temperature = max(0.0, min(float(temperature), 1.5))

        seq = self.text_to_sequence(seed)
        if not seq:
            # If user wrote a phrase with no known words, pick a thematic fallback word or first token
            words = self.tokenize_words(seed)
            return {
                "seed": seed_text,
                "quote": f"{seed.capitalize()} — try starting with words from the quote vocabulary like 'knowledge', 'science', 'life', or 'love'.",
                "words_generated": 0,
                "temperature": temperature,
                "known_seed": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        generated_tokens = list(seq)
        generated_words = []
        recent_counts = {}
        for t in seq[-6:]:
            recent_counts[t] = recent_counts.get(t, 0) + 1

        rng = np.random.default_rng()

        for _ in range(n_words):
            logits = self.forward_logits(generated_tokens)
            logits[0] = -1e9  # Ban padding index

            # Mask out indices without a vocabulary mapping
            if self.vocab_size > self.num_words:
                logits[self.num_words :] = -1e9

            # Light repetition penalty to keep quotes flowing naturally
            if repetition_penalty > 1.0:
                for tok_id, cnt in recent_counts.items():
                    if tok_id < len(logits):
                        if logits[tok_id] > 0:
                            logits[tok_id] /= repetition_penalty ** min(cnt, 3)
                        else:
                            logits[tok_id] *= repetition_penalty ** min(cnt, 3)

            # Avoid immediate identical repeat word back-to-back
            if generated_tokens:
                logits[generated_tokens[-1]] -= 4.0

            if temperature <= 0.05:
                next_idx = int(np.argmax(logits))
            else:
                scaled = logits / temperature
                if 0 < top_k < len(scaled):
                    top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                    mask = np.full_like(scaled, -1e9)
                    mask[top_idx] = scaled[top_idx]
                    scaled = mask
                probs = _softmax(scaled)
                next_idx = int(rng.choice(len(probs), p=probs))

            word = self.index_to_word.get(next_idx, "")
            if not word:
                break

            generated_tokens.append(next_idx)
            generated_words.append(word)
            recent_counts[next_idx] = recent_counts.get(next_idx, 0) + 1

        # Combine original seed text cleanly with generated words
        dangling_words = {
            "the", "a", "an", "and", "but", "or", "to", "of", "in", "on", "at",
            "by", "for", "with", "that", "which", "who", "whom", "is", "are",
            "was", "were", "be", "been", "being", "as", "if", "when", "where",
            "while", "than", "then", "so", "not", "no", "into", "from", "about",
        }
        # Extend briefly if ending on a dangling connector word
        extra = 0
        while generated_words and generated_words[-1] in dangling_words and extra < 4:
            logits = self.forward_logits(generated_tokens)
            logits[0] = -1e9
            if self.vocab_size > self.num_words:
                logits[self.num_words :] = -1e9
            for tok_id, cnt in recent_counts.items():
                if tok_id < len(logits):
                    logits[tok_id] = (
                        logits[tok_id] / (repetition_penalty ** min(cnt, 3))
                        if logits[tok_id] > 0
                        else logits[tok_id] * (repetition_penalty ** min(cnt, 3))
                    )
            if generated_tokens:
                logits[generated_tokens[-1]] -= 4.0
            next_idx = int(np.argmax(logits)) if temperature <= 0.05 else int(
                rng.choice(len(logits), p=_softmax(logits / max(temperature, 0.25)))
            )
            word = self.index_to_word.get(next_idx, "")
            if not word:
                break
            generated_tokens.append(next_idx)
            generated_words.append(word)
            recent_counts[next_idx] = recent_counts.get(next_idx, 0) + 1
            extra += 1
        # If still ending on a dangling word, trim it gently
        while len(generated_words) > 4 and generated_words[-1] in dangling_words:
            generated_words.pop()

        contractions = {
            "dont": "don't", "doesnt": "doesn't", "didnt": "didn't",
            "cant": "can't", "wont": "won't", "isnt": "isn't",
            "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
            "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
            "wouldnt": "wouldn't", "couldnt": "couldn't", "shouldnt": "shouldn't",
            "youre": "you're", "youve": "you've", "youll": "you'll", "youd": "you'd",
            "im": "I'm", "ive": "I've", "ill": "I'll", "id": "I'd",
            "weve": "we've", "well": "well", "theyre": "they're", "theyve": "they've",
            "thats": "that's", "theres": "there's", "whats": "what's", "whos": "who's",
        }
        polished = [contractions.get(w, w) for w in generated_words]

        full_text = seed.rstrip()
        if polished:
            full_text = full_text + " " + " ".join(polished)

        # Polish capitalization and standalone "i"
        full_text = re.sub(r"\bi\b", "I", full_text)
        full_text = re.sub(r"\bi'([a-z]+)\b", r"I'\1", full_text)
        if full_text:
            full_text = full_text[0].upper() + full_text[1:]
        if full_text and full_text[-1] not in ".!?":
            full_text += "."

        return {
            "seed": seed_text,
            "quote": full_text,
            "generated_words": polished,
            "words_generated": len(polished),
            "temperature": round(temperature, 2),
            "known_seed": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def search_quotes(
        self, query: str = "", author: str = "", page: int = 1, limit: int = 12
    ) -> dict:
        q = (query or "").strip().lower()
        a = (author or "").strip().lower()
        limit = max(1, min(int(limit), 50))
        page = max(1, int(page))

        filtered = self.quotes
        if q:
            filtered = [
                item
                for item in filtered
                if q in item["quote"].lower() or q in item["author"].lower()
            ]
        if a and a != "all":
            filtered = [item for item in filtered if a in item["author"].lower()]

        total = len(filtered)
        total_pages = max(1, (total + limit - 1) // limit)
        page = min(page, total_pages)
        start = (page - 1) * limit
        items = filtered[start : start + limit]

        return {
            "quotes": items,
            "total": total,
            "page": page,
            "limit": limit,
            "total_pages": total_pages,
        }

    def get_stats(self) -> dict:
        return {
            "model_file": self.model_file,
            "vocab_size": self.vocab_size,
            "known_words": len(self.index_to_word),
            "embedding_dim": self.embedding_dim,
            "lstm_units": self.lstm_units,
            "max_len": self.max_len,
            "total_quotes": len(self.quotes),
            "total_authors": self.author_count,
            "top_authors": [
                {"author": name, "count": count} for name, count in self.top_authors
            ],
            "load_time_ms": self.load_time_ms,
        }
