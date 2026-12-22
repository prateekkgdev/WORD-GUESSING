"""Semantic game engine, ranking, hint generation, and stats persistence."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
MAX_SEMANTIC_HINTS = 2
MIN_GUESSES_FOR_HINT = 3
MIN_GUESSES_FOR_LETTER_CLUE = 6
SEMANTIC_HINT_FLOOR_RANK = 25


class EmbeddingModel(Protocol):
    """Protocol for any sentence-embedding model supporting .encode()."""

    def encode(
        self,
        sentences: str | Sequence[str],
        batch_size: int = 256,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        ...


@dataclass(frozen=True)
class GuessResult:
    """Evaluated result for a single player guess or semantic hint."""

    word: str
    rank: int
    similarity: float
    temp_label: str
    temp_tier: str
    correct: bool
    is_hint: bool = False
    guess_number: int = 0


@dataclass
class RoundIndex:
    """Precomputed semantic ranking of the curated vocabulary for one secret word."""

    secret_word: str
    secret_embedding: np.ndarray
    ranked_words: List[str]
    ranked_sims: np.ndarray  # descending similarities for ranked_words (excluding secret)
    word_to_rank: Dict[str, int]
    word_to_sim: Dict[str, float]
    total_vocab: int


def get_vocab_signature(words: Sequence[str], model_name: str = MODEL_NAME) -> str:
    """Compute a stable SHA-256 signature for a vocabulary list and model."""
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\n")
    for w in words:
        h.update(w.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def encode_normalized(model: EmbeddingModel, texts: str | Sequence[str]) -> np.ndarray:
    """Encode a word or sequence of words into L2-normalized float32 vectors."""
    vecs = model.encode(
        texts,
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return arr / norms


def is_hosted_environment() -> bool:
    """Return True when running on a multi-user cloud hosting platform."""
    if os.environ.get("WORDGAME_LOCAL_STATS") == "1":
        return False
    cloud_vars = ("SPACE_ID", "RENDER", "RAILWAY_ENVIRONMENT", "FLY_APP_NAME")
    if any(os.environ.get(v) for v in cloud_vars):
        return True
    # Streamlit Community Cloud mounts source repositories under /mount/src
    return Path.cwd().as_posix().startswith("/mount/src")


def load_or_build_vocab_embeddings(
    model: EmbeddingModel,
    words: Sequence[str],
    cache_dir: str | Path = ".cache",
    model_name: str = MODEL_NAME,
) -> np.ndarray:
    """Load cached vocabulary embeddings if valid, otherwise encode and persist."""
    cache_path = Path(cache_dir)
    npz_file = cache_path / "vocab_embeddings.npz"
    sig = get_vocab_signature(words, model_name=model_name)

    if npz_file.exists():
        try:
            with np.load(npz_file, allow_pickle=False) as data:
                stored_sig = str(data["signature"].item())
                embeddings = data["embeddings"]
                if stored_sig == sig and embeddings.shape[0] == len(words):
                    return np.asarray(embeddings, dtype=np.float32)
        except Exception:
            pass

    embeddings = encode_normalized(model, list(words))
    try:
        cache_path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_file,
            signature=np.array(sig),
            embeddings=embeddings.astype(np.float32),
        )
    except OSError:
        # Read-only container filesystems can still serve embeddings from memory.
        pass
    return embeddings


def build_round_index(
    secret_word: str,
    vocab_words: Sequence[str],
    vocab_embeddings: np.ndarray,
    model: Optional[EmbeddingModel] = None,
) -> RoundIndex:
    """Precompute semantic ranks across the curated vocabulary for a secret word."""
    target = secret_word.strip().lower()
    word_to_idx = {w: i for i, w in enumerate(vocab_words)}

    if target in word_to_idx:
        secret_emb = vocab_embeddings[word_to_idx[target]]
    elif model is not None:
        secret_emb = encode_normalized(model, target)
    else:
        raise ValueError(f"Secret word '{target}' not in vocabulary and no model provided.")

    sims = vocab_embeddings @ secret_emb

    other_indices = [i for i, w in enumerate(vocab_words) if w != target]
    other_sims = sims[other_indices]
    order = np.argsort(-other_sims, kind="stable")

    ranked_words = [vocab_words[other_indices[idx]] for idx in order]
    ranked_sims = other_sims[order]

    word_to_rank: Dict[str, int] = {target: 1}
    word_to_sim: Dict[str, float] = {target: 1.0}
    for pos, w in enumerate(ranked_words):
        word_to_rank[w] = pos + 2
        word_to_sim[w] = float(ranked_sims[pos])

    return RoundIndex(
        secret_word=target,
        secret_embedding=secret_emb,
        ranked_words=ranked_words,
        ranked_sims=ranked_sims,
        word_to_rank=word_to_rank,
        word_to_sim=word_to_sim,
        total_vocab=len(vocab_words),
    )


def classify_temperature(rank: int, similarity: float) -> Tuple[str, str]:
    """Map rank and cosine similarity to a display label and tier key."""
    if rank == 1:
        return "🎯 EXACT MATCH", "exact"
    if rank <= 15 or similarity >= 0.72:
        return "🔥 SCORCHING", "scorching"
    if rank <= 60 or similarity >= 0.56:
        return "♨️ HOT", "hot"
    if rank <= 200 or similarity >= 0.42:
        return "🌤️ WARM", "warm"
    if rank <= 500 or similarity >= 0.30:
        return "💧 COOL", "cool"
    return "❄️ COLD", "cold"


def validate_guess(
    raw_input: str,
    valid_dictionary: Optional[Set[str]],
    already_tried: Iterable[str],
) -> Tuple[str, str]:
    """Validate and normalize a player's guess.

    Returns (status, value_or_message). status == 'ok' indicates valid normalized word.
    """
    word = raw_input.strip().lower()
    if not word:
        return "empty", "Type a word first."
    if not word.isalpha():
        return "invalid_format", "Enter a single English word using letters only (A-Z)."

    tried_set = {w.lower() for w in already_tried}
    if word in tried_set:
        return "duplicate", f"You already tried '{word}'."

    if valid_dictionary is not None and word not in valid_dictionary:
        return "unknown_word", f"'{word}' wasn't found in the dictionary. Try another word."

    return "ok", word


def evaluate_guess(
    word: str,
    round_index: RoundIndex,
    model: Optional[EmbeddingModel] = None,
    is_hint: bool = False,
    guess_number: int = 0,
) -> GuessResult:
    """Evaluate a validated guess against the current round's semantic index."""
    normalized = word.strip().lower()

    if normalized == round_index.secret_word:
        label, tier = classify_temperature(1, 1.0)
        return GuessResult(
            word=normalized,
            rank=1,
            similarity=1.0,
            temp_label=label,
            temp_tier=tier,
            correct=True,
            is_hint=is_hint,
            guess_number=guess_number,
        )

    if normalized in round_index.word_to_rank:
        rank = round_index.word_to_rank[normalized]
        sim = round_index.word_to_sim[normalized]
    else:
        if model is None:
            raise ValueError(f"Word '{normalized}' is outside curated vocab and no model provided.")
        emb = encode_normalized(model, normalized)
        sim = float(np.dot(emb, round_index.secret_embedding))
        # Position in descending sorted similarities of non-secret vocab words.
        pos = int(np.searchsorted(-round_index.ranked_sims, -sim, side="left"))
        rank = pos + 2

    label, tier = classify_temperature(rank, sim)
    return GuessResult(
        word=normalized,
        rank=rank,
        similarity=sim,
        temp_label=label,
        temp_tier=tier,
        correct=False,
        is_hint=is_hint,
        guess_number=guess_number,
    )


def _is_trivial_variant(candidate: str, secret: str) -> bool:
    """Avoid giving hints that are trivial singular/plural shifts of the secret word."""
    return (
        candidate == secret
        or candidate + "s" == secret
        or secret + "s" == candidate
        or candidate + "es" == secret
        or secret + "es" == candidate
    )


def pick_semantic_hint(
    round_index: RoundIndex,
    excluded_words: Iterable[str],
    best_rank_so_far: Optional[int],
    floor_rank: int = SEMANTIC_HINT_FLOOR_RANK,
) -> Optional[GuessResult]:
    """Select an unguessed word that nudges the player closer without spoiling top ranks."""
    excluded = {w.strip().lower() for w in excluded_words}
    total_other = len(round_index.ranked_words)
    if total_other == 0:
        return None

    # Once the player is already inside the scorching zone, semantic hints stop.
    if best_rank_so_far is not None and best_rank_so_far <= floor_rank:
        return None

    effective_floor = min(floor_rank, total_other + 1)

    if best_rank_so_far is None or best_rank_so_far > 450:
        target_rank = min(350, max(effective_floor, total_other // 3))
    else:
        target_rank = max(effective_floor, int(best_rank_so_far * 0.72))
        if target_rank >= best_rank_so_far and best_rank_so_far > effective_floor:
            target_rank = best_rank_so_far - 1

    target_idx = min(max(0, target_rank - 2), total_other - 1)

    # Search outward from target_idx, preferring non-trivial semantic neighbors
    # at or above the floor rank.
    for pass_allow_trivial in (False, True):
        for offset in range(total_other):
            for idx in (target_idx + offset, target_idx - offset):
                if 0 <= idx < total_other:
                    candidate_rank = idx + 2
                    if candidate_rank < effective_floor:
                        continue
                    candidate = round_index.ranked_words[idx]
                    if candidate in excluded:
                        continue
                    if not pass_allow_trivial and _is_trivial_variant(
                        candidate, round_index.secret_word
                    ):
                        continue
                    return evaluate_guess(
                        candidate,
                        round_index,
                        is_hint=True,
                        guess_number=0,
                    )
    return None


def build_letter_clue(
    secret_word: str,
    clue_level: int,
    category: str = "General",
) -> str:
    """Build a subtle progressive clue: length/vowels -> category -> starting letter."""
    n = len(secret_word)
    vowels = sum(1 for ch in secret_word.lower() if ch in "aeiou")
    vowel_txt = f"{vowels} vowel{'s' if vowels != 1 else ''}"

    if clue_level <= 1:
        return f"Length: {n} letters · {vowel_txt}"
    if clue_level == 2:
        return f"Category: {category} · {n} letters · {vowel_txt}"
    return f"Starts with '{secret_word[0].upper()}' · Category: {category} · {n} letters"


def get_top_closest_words(
    round_index: RoundIndex,
    top_n: int = 15,
) -> List[GuessResult]:
    """Return the top_n closest vocabulary words (excluding the secret word itself)."""
    results: List[GuessResult] = []
    for pos, word in enumerate(round_index.ranked_words[:top_n]):
        rank = pos + 2
        sim = float(round_index.ranked_sims[pos])
        label, tier = classify_temperature(rank, sim)
        results.append(
            GuessResult(
                word=word,
                rank=rank,
                similarity=sim,
                temp_label=label,
                temp_tier=tier,
                correct=False,
            )
        )
    return results


def pick_daily_word(words: Sequence[str], target_date: Optional[dt.date] = None) -> str:
    """Deterministically select the Daily Challenge word for a given date."""
    if not words:
        raise ValueError("Vocabulary cannot be empty.")
    day = target_date or dt.date.today()
    digest = hashlib.sha256(day.isoformat().encode("utf-8")).hexdigest()
    idx = int(digest, 16) % len(words)
    return words[idx]


def pick_random_word(
    words: Sequence[str],
    exclude: Optional[str] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Pick a random word from words, avoiding immediate repeat when possible."""
    if not words:
        raise ValueError("Vocabulary cannot be empty.")
    pool = [w for w in words if w != exclude] if (exclude and len(words) > 1) else list(words)
    chooser = rng or random
    return chooser.choice(pool)


def default_stats() -> Dict:
    """Return fresh persistent player statistics structure."""
    return {
        "games_played": 0,
        "games_won": 0,
        "current_streak": 0,
        "best_streak": 0,
        "best_guesses": None,
        "daily_history": {},
    }


def load_stats(stats_path: str | Path = ".cache/stats.json") -> Dict:
    """Load player statistics from disk safely."""
    path = Path(stats_path)
    if not path.exists():
        return default_stats()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        base = default_stats()
        base.update({k: v for k, v in data.items() if k in base})
        if not isinstance(base["daily_history"], dict):
            base["daily_history"] = {}
        return base
    except Exception:
        return default_stats()


def save_stats(stats: Dict, stats_path: str | Path = ".cache/stats.json") -> None:
    """Persist player statistics to disk safely."""
    try:
        path = Path(stats_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    except OSError:
        pass


def record_game_result(
    stats: Dict,
    won: bool,
    guesses_count: int,
    hints_count: int,
    secret_word: str,
    mode: str,
    daily_date: Optional[str] = None,
) -> Dict:
    """Update stats dict in-place after a round finishes (win or give up)."""
    stats["games_played"] = int(stats.get("games_played", 0)) + 1
    if won:
        stats["games_won"] = int(stats.get("games_won", 0)) + 1
        stats["current_streak"] = int(stats.get("current_streak", 0)) + 1
        stats["best_streak"] = max(int(stats.get("best_streak", 0)), stats["current_streak"])
        prev_best = stats.get("best_guesses")
        if prev_best is None or guesses_count < prev_best:
            stats["best_guesses"] = guesses_count
    else:
        stats["current_streak"] = 0

    if mode == "Daily Challenge" and daily_date:
        history = stats.setdefault("daily_history", {})
        history[daily_date] = {
            "won": won,
            "guesses": guesses_count,
            "hints": hints_count,
            "word": secret_word,
        }
    return stats
