"""Unit tests for the semantic word game vocabulary and engine."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from engine import (
    build_letter_clue,
    build_round_index,
    classify_temperature,
    default_stats,
    evaluate_guess,
    get_top_closest_words,
    load_or_build_vocab_embeddings,
    load_stats,
    pick_daily_word,
    pick_random_word,
    pick_semantic_hint,
    record_game_result,
    save_stats,
    validate_guess,
)
from vocab import (
    get_all_curated_words,
    get_categories,
    get_vocab_entries,
    get_word_metadata,
)


class MockModel:
    """Deterministic lightweight embedding model for fast unit testing."""

    _VECTORS = {
        "ocean": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "sea": np.array([0.95, 0.25, 0.0, 0.0], dtype=np.float32),
        "oceans": np.array([0.98, 0.1, 0.0, 0.0], dtype=np.float32),
        "wave": np.array([0.85, 0.5, 0.0, 0.0], dtype=np.float32),
        "river": np.array([0.75, 0.65, 0.0, 0.0], dtype=np.float32),
        "boat": np.array([0.6, 0.7, 0.2, 0.0], dtype=np.float32),
        "mountain": np.array([0.1, 0.9, 0.3, 0.0], dtype=np.float32),
        "coffee": np.array([0.0, 0.1, 0.98, 0.1], dtype=np.float32),
        "keyboard": np.array([0.0, 0.0, 0.1, 0.99], dtype=np.float32),
    }

    def encode(
        self,
        sentences: str | Sequence[str],
        batch_size: int = 256,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        single = isinstance(sentences, str)
        items = [sentences] if single else list(sentences)
        rows = []
        for s in items:
            vec = self._VECTORS.get(
                s.lower().strip(),
                np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
            )
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        out = np.stack(rows, axis=0)
        return out[0] if single else out


def test_vocab_integrity():
    words = get_all_curated_words()
    assert len(words) > 1000
    assert len(words) == len(set(words)), "Curated words must be unique"
    assert all(w.isalpha() and w == w.lower() for w in words)
    assert len(get_categories()) >= 8
    easy = get_vocab_entries(difficulty="easy")
    assert len(easy) > 200
    cat, diff = get_word_metadata("ocean")
    assert cat == "Nature & Weather"
    assert diff == "easy"


def test_embedding_cache_roundtrip(tmp_path: Path):
    model = MockModel()
    words = ["ocean", "sea", "wave", "coffee", "keyboard"]
    embs1 = load_or_build_vocab_embeddings(model, words, cache_dir=tmp_path)
    assert embs1.shape == (5, 4)
    assert (tmp_path / "vocab_embeddings.npz").exists()

    # Second load should hit disk cache and return identical normalized vectors.
    embs2 = load_or_build_vocab_embeddings(model, words, cache_dir=tmp_path)
    np.testing.assert_allclose(embs1, embs2)


def test_round_ranking_and_out_of_vocab_guess():
    model = MockModel()
    vocab = ["ocean", "wave", "river", "boat", "mountain", "coffee", "keyboard"]
    embs = model.encode(vocab, normalize_embeddings=True)
    r_idx = build_round_index("ocean", vocab, embs, model=model)

    exact = evaluate_guess("ocean", r_idx, model=model, guess_number=1)
    assert exact.correct is True
    assert exact.rank == 1
    assert exact.temp_tier == "exact"

    wave_res = evaluate_guess("wave", r_idx, model=model, guess_number=2)
    coffee_res = evaluate_guess("coffee", r_idx, model=model, guess_number=3)
    assert wave_res.correct is False
    assert wave_res.rank < coffee_res.rank

    # 'sea' is not in vocab above, but MockModel ranks it at the top non-secret slot (#2)
    # with higher similarity than 'wave'.
    sea_res = evaluate_guess("sea", r_idx, model=model, guess_number=4)
    assert sea_res.rank == 2
    assert sea_res.similarity > wave_res.similarity


def test_validate_guess():
    valid_dict = {"ocean", "coffee", "wave"}
    assert validate_guess("  ", valid_dict, [])[0] == "empty"
    assert validate_guess("ocean 2", valid_dict, [])[0] == "invalid_format"
    assert validate_guess("ocean", valid_dict, ["Ocean"])[0] == "duplicate"
    assert validate_guess("asdfgh", valid_dict, [])[0] == "unknown_word"
    assert validate_guess(" Coffee ", valid_dict, ["ocean"]) == ("ok", "coffee")


def test_semantic_hint_avoids_trivial_plural_and_respects_floor():
    model = MockModel()
    vocab = ["ocean", "oceans", "sea", "wave", "river", "boat", "mountain", "coffee"]
    embs = model.encode(vocab, normalize_embeddings=True)
    r_idx = build_round_index("ocean", vocab, embs, model=model)

    # Blocked when player is already at or inside the floor rank.
    assert pick_semantic_hint(r_idx, excluded_words=[], best_rank_so_far=3, floor_rank=3) is None

    # With floor_rank=3, hints avoid rank #2 ('oceans'/'sea') and excluded words.
    hint = pick_semantic_hint(r_idx, excluded_words=["boat"], best_rank_so_far=6, floor_rank=3)
    assert hint is not None
    assert hint.is_hint is True
    assert hint.rank >= 3
    assert hint.word not in {"ocean", "oceans", "boat"}


def test_letter_clue_progression():
    c1 = build_letter_clue("ocean", 1, "Nature & Weather")
    c2 = build_letter_clue("ocean", 2, "Nature & Weather")
    c3 = build_letter_clue("ocean", 3, "Nature & Weather")
    assert "5 letters" in c1 and "3 vowels" in c1 and "O" not in c1
    assert "Nature & Weather" in c2 and "5 letters" in c2 and "O" not in c2
    assert "Starts with 'O'" in c3 and "Nature & Weather" in c3 and "N" not in c3.split("Starts with 'O'")[0]


def test_top_closest_and_temperature():
    model = MockModel()
    vocab = ["ocean", "wave", "river", "coffee"]
    embs = model.encode(vocab, normalize_embeddings=True)
    r_idx = build_round_index("ocean", vocab, embs, model=model)
    top = get_top_closest_words(r_idx, top_n=2)
    assert [t.word for t in top] == ["wave", "river"]
    assert classify_temperature(1, 1.0)[1] == "exact"
    assert classify_temperature(700, 0.1)[1] == "cold"


def test_daily_word_deterministic_and_random_exclusion():
    words = ["ocean", "mountain", "coffee", "guitar"]
    d = dt.date(2026, 12, 22)
    assert pick_daily_word(words, d) == pick_daily_word(words, d)
    picked = pick_random_word(["ocean", "coffee"], exclude="ocean")
    assert picked == "coffee"


def test_stats_persistence_and_streaks(tmp_path: Path):
    stats_file = tmp_path / "stats.json"
    stats = default_stats()
    record_game_result(stats, won=True, guesses_count=6, hints_count=0, secret_word="ocean", mode="Free Play")
    record_game_result(stats, won=True, guesses_count=4, hints_count=1, secret_word="wave", mode="Daily Challenge", daily_date="2026-12-22")
    assert stats["current_streak"] == 2
    assert stats["best_guesses"] == 4
    assert "2026-12-22" in stats["daily_history"]

    save_stats(stats, stats_file)
    loaded = load_stats(stats_file)
    assert loaded == stats

    record_game_result(loaded, won=False, guesses_count=10, hints_count=2, secret_word="coffee", mode="Free Play")
    assert loaded["current_streak"] == 0
    assert loaded["best_streak"] == 2
