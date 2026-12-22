# 🧠 Semantic Word Guessing Game

**Where meaning does the talking.**

[![Live Demo](https://img.shields.io/badge/🎮_Play_Live-Streamlit_App-FF4B4B?style=for-the-badge)](https://word-guessing-game9.streamlit.app/)

> 🚀 **Live App:** **[https://word-guessing-game9.streamlit.app/](https://word-guessing-game9.streamlit.app/)** — No installation needed, play directly in your browser!

An AI-powered semantic word guessing game inspired by Contexto. Instead of matching letters, players guess any English word and receive a real-time semantic rank and temperature score powered by `sentence-transformers` (`all-MiniLM-L6-v2`) embeddings.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![Sentence-Transformers](https://img.shields.io/badge/Model-all--MiniLM--L6--v2-10B981)
![NumPy](https://img.shields.io/badge/Compute-NumPy-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC)

---

## 🎮 How to Play

1. **Enter your name** on the welcome screen, then pick **🎲 Free Play**, **📅 Daily Challenge**, **🎉 Create Party**, or **🤝 Join Party**.
2. **Enter any single word** and press **Enter** (or click **Guess**). Spelling similarities are ignored — the AI evaluates **conceptual meaning**.
2. **Follow the Rank & Heat Bar**:
   - **Rank `#1`** is the exact secret word.
   - Lower rank = closer meaning to the secret word.
   - Temperature tiers guide you from **❄️ COLD** → **💧 COOL** → **🌤️ WARM** → **♨️ HOT** → **🔥 SCORCHING** → **🎯 EXACT MATCH**.
3. **Example Walkthrough** *(suppose the secret word is `ocean`)*:
   - `keyboard` → ❄️ Cold (`Rank #980`)
   - `mountain` → 💧 Cool (`Rank #419`)
   - `river` → ♨️ Hot (`Rank #28`)
   - `sea` → 🔥 Scorching (`Rank #2`)
   - `ocean` → 🎯 Exact Match (`Rank #1`)
4. **Use Hints Strategically**:
   - Hints and clues unlock after **3 guesses**.
   - **💡 Semantic Hint** *(max 2 per round)* reveals an unguessed word closer to the secret, while **stopping at Rank `#25`** so you solve the final stretch yourself.
   - **🔍 Clue** *(3 levels)* reveals `Length & Vowels` → `Category` → `Starting Letter` (unlocks at **6+ guesses**).
5. **Switch Modes Anytime** from the Welcome screen or sidebar:
   - **🎲 Free Play**: Filter by Difficulty (`All`, `Easy`, `Medium`, `Hard`) and 10 thematic categories.
   - **📅 Daily Challenge**: One deterministic word per calendar day.
   - **🎉 Create Party / 🤝 Join Party**: Create a 6-character room code (or share `?party=CODE`), wait in the live lobby, and race friends on the same secret word with a real-time leaderboard!

---

## ✨ Features

- **Curated Secret-Word Bank (`1,209` words)** — Hand-curated, recognizable English words organized across **10 categories** and **3 difficulty tiers** (`Easy`: 460, `Medium`: 451, `Hard`: 306), while allowing players to guess any single alphabetic word freely.
- **True Semantic Ranking** — Ranks every guess by cosine similarity against the secret word's semantic neighborhood with proportional logarithmic heat bars.
- **Keyboard-Friendly UX & Post-Game Explorer** — Press **Enter** to submit, automatic input clearing, duplicate guard (showing the existing rank), two-step **Give Up** confirmation, copyable emoji share summary, and a **Top 15 Closest Words** semantic breakdown after each round.
- **Fast Startup & Cloud-Ready** — Precomputes and caches normalized embeddings in `.cache/vocab_embeddings.npz`, with automatic per-session stats isolation when hosted online.

---

## 🚀 Quick Start (Local)

### 1. Open the project folder

```bash
cd wordgame
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run word_game.py
```

The app opens in your browser at `http://localhost:8501`.

---

## 🌐 Deploying Live

This repository is pre-configured for cloud hosting with `requirements.txt`, `.streamlit/config.toml`, and `.gitignore`.

### Option A: Streamlit Community Cloud (Free for Public GitHub Repos)

1. Push the project files (`word_game.py`, `engine.py`, `vocab.py`, `requirements.txt`, `.streamlit/config.toml`) to your GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and click **Create app** / **New app**.
3. Select your repository (`WORD-GUESSING`) and branch (`main`), set **Main file path** to `word_game.py`, and click **Deploy**.

### Option B: Hugging Face Spaces (Paid / PRO Compute)

1. Note that Hugging Face Spaces only offers **Static** Spaces on the free tier; Python/Docker compute Spaces require a Hugging Face **PRO** subscription.
2. On a paid Space using Docker, run `streamlit run word_game.py --server.port 7860 --server.address 0.0.0.0`.

> [!NOTE]
> When running on hosted platforms (detected via `SPACE_ID`, `RENDER`, `RAILWAY_ENVIRONMENT`, `FLY_APP_NAME`, or `/mount/src`), player streaks and Daily Challenge history are stored per browser session rather than shared on disk across visitors.

---

## 🧪 Running Tests

Unit tests use a lightweight `MockModel` so the suite runs in under a second without loading neural network weights:

```bash
python -m pytest -v
```

---

## 📚 Documentation

### 1. Technology Stack & Why Each Tool Is Used

| Technology / Library | Role in Project | How It Is Used |
| --- | --- | --- |
| **Python 3.10+** | Core language | Powers all vocabulary curation, NLP ranking, caching, UI logic, and tests with `dataclasses`, `typing`, `pathlib`, `hashlib`, `json`, `html`, and `math`. |
| **Streamlit (`>=1.40.0`)** | Web UI & state runtime | Renders the dark-themed app, `@st.cache_resource` singletons, `st.form` (Enter-to-submit + auto-clear), sidebar controls, `st.session_state`, and `AppTest` smoke testing. |
| **Sentence-Transformers (`>=3.0.0`)** | Semantic AI embeddings | Loads `all-MiniLM-L6-v2` to map words into 384-dimensional dense meaning vectors where conceptually related words lie close together. |
| **PyTorch (CPU backend)** | Model inference engine | Executes the underlying MiniLM transformer layers inside `SentenceTransformer.encode(...)`. |
| **NumPy (`>=1.26.0`)** | Vector math & fast ranking | Computes L2 normalization, vectorized dot-product cosine similarities (`vocab_embeddings @ secret_embedding`), descending `np.argsort`, `np.searchsorted` for out-of-vocab rank lookup, and `.npz` binary cache storage. |
| **SHA-256 (`hashlib`)** | Deterministic hashing | Generates daily challenge seeds from ISO dates (`YYYY-MM-DD`) and vocabulary/model cache invalidation signatures. |
| **HTML / CSS (sanitized via `html.escape`)** | Custom UI components | Renders the 4-card stats strip, proportional heat-bar guess rows, clue banner, and Top-15 closest words grid safely inside Streamlit. |
| **Pytest (`pytest`)** | Automated test suite | Runs unit tests in `tests/test_engine.py` using `MockModel` and `tmp_path` fixtures. |

---

### 2. Project Structure

```text
wordgame/
├── word_game.py              # Streamlit UI, welcome/party screens, custom CSS, and round lifecycle
├── party.py                  # Thread-safe multiplayer PartyStore, lobby, and live leaderboard
├── engine.py                 # Embedding cache, semantic ranking, hints, validation, and stats
├── vocab.py                  # Curated 1,209-word bank (10 categories x 3 tiers) + dictionary loader
├── words.txt                 # 370,105-word English list (available via load_dictionary)
├── requirements.txt          # Python runtime dependencies
├── .gitignore                # Excludes .cache/, __pycache__/, and test artifacts from Git
├── .streamlit/
│   └── config.toml           # Dark theme palette and headless server configuration
└── tests/
    ├── test_engine.py        # Unit tests for vocab, caching, ranking, hints, and stats
    └── test_party.py         # Unit tests for party creation, joining, scoring, and host transfer
```

---

### 3. Architecture & Data Flow

1. **Startup (`load_vocab_resources`)**:
   - `load_model()` loads `all-MiniLM-L6-v2` (trying `local_files_only=True` first for fast offline/cached startup, then falling back to remote download).
   - `get_all_curated_words()` collects the `1,209` unique secret words from `WORD_BANK`.
   - `load_or_build_vocab_embeddings()` checks `.cache/vocab_embeddings.npz` against `get_vocab_signature()`. If valid, it loads the `(1209, 384)` float32 matrix from disk; otherwise it batch-encodes all words via `encode_normalized()` and saves the compressed archive.
2. **Round Initialization (`start_new_round`)**:
   - In **Daily Challenge**, `pick_daily_word()` deterministically hashes today's ISO date to select the same secret word for everyone.
   - In **Free Play**, `get_filtered_pool()` filters `WORD_BANK` by difficulty/category and `pick_random_word()` picks a word different from the previous round.
   - `build_round_index()` computes `vocab_embeddings @ secret_embedding`, sorts the `1,208` other words descending by similarity, and builds `word_to_rank` (`#1` for exact secret word, `#2..#1209` for neighbors).
3. **Guess Pipeline**:
   - `validate_guess()` trims, lowercases, checks `isalpha()`, and rejects empty or already-guessed words.
   - `evaluate_guess()` returns `#1` (`correct=True`) on exact match, looks up curated words in `word_to_rank` in $O(1)$ time, or encodes out-of-vocabulary guesses on the fly and locates their rank position via `np.searchsorted`.
   - `classify_temperature()` assigns the heat tier (`exact`, `scorching`, `hot`, `warm`, `cool`, `cold`).
   - `render_guess_card()` renders the guess with a logarithmic bar width computed by `rank_to_bar_width()`.
4. **End of Round**:
   - On win or confirmed Give Up, `record_game_result()` updates played/won counts, streaks, best guess score, and Daily history (persisted to `.cache/stats.json` locally when `not is_hosted_environment()`).
   - `build_share_summary()` formats an emoji trail for sharing, and `get_top_closest_words()` displays the top 15 semantic neighbors.

---

### 4. Complete Function & Class Reference

#### `vocab.py` — Curated Word Bank & Dictionary

| Symbol | Signature / Type | Purpose & How It Is Used |
| --- | --- | --- |
| `WORD_BANK` | `Dict[str, Dict[str, Tuple[str, ...]]]` | Nested mapping of 10 categories × 3 tiers (`easy`, `medium`, `hard`) containing `1,209` unique secret words. |
| `get_vocab_entries` | `get_vocab_entries(difficulty="all", category="all") -> List[Tuple[str, str, str]]` | Deduplicates and returns `(word, category, difficulty)` tuples matching optional filters; used by `get_all_curated_words` and `get_filtered_pool`. |
| `get_all_curated_words` | `get_all_curated_words() -> List[str]` | Returns the full deterministic list of curated words; used at startup to build the embedding matrix. |
| `get_word_metadata` | `get_word_metadata(word) -> Tuple[str, str]` | Looks up `(category, difficulty)` for a secret word; used in Level 2/3 clues and post-game win/reveal banners. |
| `get_categories` | `get_categories() -> List[str]` | Returns the 10 category names for the sidebar filter dropdown. |
| `load_dictionary` | `load_dictionary(path="words.txt") -> Set[str]` | Loads `words.txt` combined with `WORD_BANK` into a lowercase alphabetic set if strict dictionary validation is desired. |

#### `engine.py` — Core Semantic & Game Engine

| Symbol | Signature / Type | Purpose & How It Is Used |
| --- | --- | --- |
| `EmbeddingModel` | `Protocol` | Structural typing protocol requiring `.encode(...)`; allows `SentenceTransformer` in production and `MockModel` in unit tests. |
| `GuessResult` | `@dataclass(frozen=True)` | Immutable record storing `word`, `rank`, `similarity`, `temp_label`, `temp_tier`, `correct`, `is_hint`, and `guess_number`. |
| `RoundIndex` | `@dataclass` | Holds `secret_word`, `secret_embedding`, `ranked_words`, `ranked_sims`, `word_to_rank`, `word_to_sim`, and `total_vocab` for one active round. |
| `get_vocab_signature` | `get_vocab_signature(words, model_name=MODEL_NAME) -> str` | Hashes model name and word order with SHA-256 to invalidate `.cache/vocab_embeddings.npz` whenever `vocab.py` changes. |
| `encode_normalized` | `encode_normalized(model, texts) -> np.ndarray` | Encodes one word or a batch of words into L2-normalized `float32` vectors so cosine similarity equals a fast dot product. |
| `is_hosted_environment` | `is_hosted_environment() -> bool` | Checks hosting env vars (`SPACE_ID`, `RENDER`, `RAILWAY_ENVIRONMENT`, `FLY_APP_NAME`) or `/mount/src` (unless `WORDGAME_LOCAL_STATS=1`) to isolate multi-user stats. |
| `load_or_build_vocab_embeddings` | `load_or_build_vocab_embeddings(model, words, cache_dir=".cache", model_name=MODEL_NAME) -> np.ndarray` | Loads cached embeddings if signature matches; otherwise encodes and saves compressed `.npz` (falling back safely on read-only filesystems). |
| `build_round_index` | `build_round_index(secret_word, vocab_words, vocab_embeddings, model=None) -> RoundIndex` | Computes cosine similarities against the entire curated vocabulary and builds descending semantic ranks (`#1` secret, `#2..#N` neighbors). |
| `classify_temperature` | `classify_temperature(rank, similarity) -> Tuple[str, str]` | Maps `(rank, similarity)` to display badge and tier key (`exact`, `scorching`, `hot`, `warm`, `cool`, `cold`). |
| `validate_guess` | `validate_guess(raw_input, valid_dictionary, already_tried) -> Tuple[str, str]` | Normalizes input and returns status (`ok`, `empty`, `invalid_format`, `duplicate`, `unknown_word`) plus normalized word or message. |
| `evaluate_guess` | `evaluate_guess(word, round_index, model=None, is_hint=False, guess_number=0) -> GuessResult` | Scores a validated guess via $O(1)$ lookup (curated words) or real-time encoding + `np.searchsorted` (out-of-vocab words). |
| `_is_trivial_variant` | `_is_trivial_variant(candidate, secret) -> bool` | Internal helper preventing `pick_semantic_hint` from suggesting simple `-s` / `-es` plurals of the secret word. |
| `pick_semantic_hint` | `pick_semantic_hint(round_index, excluded_words, best_rank_so_far, floor_rank=25) -> Optional[GuessResult]` | Selects an unguessed neighbor nudging the player closer (~72% of best rank, or ~350 if far away), refusing hints inside `floor_rank` (`#25`). |
| `build_letter_clue` | `build_letter_clue(secret_word, clue_level, category="General") -> str` | Builds progressive clues: Level 1 (`length` + `vowels`), Level 2 (+ `category`), Level 3 (+ `starting letter`). |
| `get_top_closest_words` | `get_top_closest_words(round_index, top_n=15) -> List[GuessResult]` | Returns the `top_n` closest vocabulary neighbors for the post-game semantic explorer. |
| `pick_daily_word` | `pick_daily_word(words, target_date=None) -> str` | Deterministically selects the Daily Challenge word from `SHA-256(date.isoformat())`. |
| `pick_random_word` | `pick_random_word(words, exclude=None, rng=None) -> str` | Picks a random Free Play secret word while avoiding immediate repeats. |
| `default_stats` | `default_stats() -> Dict` | Returns a fresh stats dictionary (`games_played`, `games_won`, `current_streak`, `best_streak`, `best_guesses`, `daily_history`). |
| `load_stats` | `load_stats(stats_path=".cache/stats.json") -> Dict` | Safely loads stats JSON from disk with fallback to `default_stats()` if missing or corrupted. |
| `save_stats` | `save_stats(stats, stats_path=".cache/stats.json") -> None` | Writes stats JSON to disk, ignoring `OSError` on read-only filesystems. |
| `record_game_result` | `record_game_result(stats, won, guesses_count, hints_count, secret_word, mode, daily_date=None) -> Dict` | Updates win/loss counters, streaks, best guess count, and `daily_history` after a round ends. |

#### `party.py` — Multiplayer Party Rooms

| Symbol | Signature / Type | Purpose & How It Is Used |
| --- | --- | --- |
| `PlayerState` | `@dataclass` | Tracks one player's `player_id`, `name`, `is_host`, `guesses_count`, `hints_used`, `best_rank`, `latest_temp_label`, `solved`, and `gave_up`. |
| `PartyRoom` | `@dataclass` | Holds room `code`, `host_id`, `difficulty`, `category`, `status` (`waiting` / `playing`), `round_number`, `secret_word`, and `players`. |
| `normalize_party_code` | `normalize_party_code(raw_code) -> str` | Strips non-alphanumeric characters and uppercases user-entered party codes. |
| `normalize_player_name` | `normalize_player_name(raw_name) -> str` | Collapses extra whitespace and caps player display names at 24 characters. |
| `PartyStore` | `class` | Thread-safe (`threading.RLock`) store shared via `@st.cache_resource` managing room creation, joining, round starts, progress updates, host transfer, and stale-room pruning. |

#### `word_game.py` — Streamlit Interface Helpers

| Symbol | Signature / Type | Purpose & How It Is Used |
| --- | --- | --- |
| `load_model` | `load_model() -> SentenceTransformer` | `@st.cache_resource` loader for `all-MiniLM-L6-v2` with local-cache-first fallback. |
| `load_vocab_resources` | `load_vocab_resources() -> Tuple[SentenceTransformer, List[str], np.ndarray]` | `@st.cache_resource` loader combining `load_model()`, `get_all_curated_words()`, and `load_or_build_vocab_embeddings()`. |
| `get_party_store` | `get_party_store() -> PartyStore` | `@st.cache_resource` singleton shared across all connected player sessions for Party Mode. |
| `rank_to_bar_width` | `rank_to_bar_width(rank, total_vocab) -> int` | Converts rank into a smooth logarithmic progress-bar width (`6%–100%`) so closeness differences are visually clear. |
| `render_guess_card` | `render_guess_card(item, total_vocab, is_latest=False) -> str` | Builds XSS-safe (`html.escape`) HTML for each guess row with colored border, fill bar, rank pill, and hint/guess badge. |
| `build_share_summary` | `build_share_summary(mode, won, guesses, hints_used, daily_date=None, party_code=None) -> str` | Formats the copyable post-game result card with mode/party code, guess count, hint count, and temperature emoji trail. |
| `get_filtered_pool` | `get_filtered_pool(difficulty, category) -> List[str]` | Filters `WORD_BANK` via `get_vocab_entries` for Free Play and Party rounds. |
| `pick_word_for_party` | `pick_word_for_party(difficulty, category, exclude) -> str` | Selects the shared secret word for a Party round without repeating the previous round's word. |
| `init_round_for_secret` | `init_round_for_secret(secret, mode, difficulty, category, daily_date=None, party_round_number=0) -> None` | Initializes `RoundIndex` and resets per-round `st.session_state` fields for Solo or Party rounds. |
| `start_new_solo_round` | `start_new_solo_round(mode, difficulty, category, exclude_word=None) -> None` | Selects a Solo Free Play or Daily Challenge word and calls `init_round_for_secret`. |
| `sync_party_progress` | `sync_party_progress() -> None` | Pushes the player's latest guess count, best rank, and solved/gave-up status to `PartyStore`. |
| `render_how_to_play_expander` | `render_how_to_play_expander(expanded=False) -> None` | Renders the collapsible **How to Play & About the Game** guide. |
| `render_gameplay_board` | `render_gameplay_board(sort_by, is_party=False) -> None` | Shared gameplay UI (metrics strip, guess form, hints/clues, post-game explorer, and guess list) used by both Solo and Party modes. |

---

### 5. Temperature & Scoring Thresholds

`classify_temperature(rank, similarity)` uses combined rank and similarity rules:

| Tier | Badge | Condition |
| --- | --- | --- |
| Exact | 🎯 `EXACT MATCH` | `rank == 1` |
| Scorching | 🔥 `SCORCHING` | `rank <= 15` or `similarity >= 0.72` |
| Hot | ♨️ `HOT` | `rank <= 60` or `similarity >= 0.56` |
| Warm | 🌤️ `WARM` | `rank <= 200` or `similarity >= 0.42` |
| Cool | 💧 `COOL` | `rank <= 500` or `similarity >= 0.30` |
| Cold | ❄️ `COLD` | All remaining guesses |

---

### 6. Caching, Persistence & Configuration

- **Embedding Cache (`.cache/vocab_embeddings.npz`)**: Automatically rebuilds if `vocab.py` changes, and falls back gracefully to in-memory computation if the filesystem is read-only.
- **Local Stats (`.cache/stats.json`)**: Persists local player stats and Daily history. Disabled automatically on hosted platforms so visitors never share state.
- **Environment Variable Override**: Set `WORDGAME_LOCAL_STATS=1` to force disk stats persistence in any environment.
- **Streamlit Theme (`.streamlit/config.toml`)**: Configures dark palette (`#0b1120` background, `#10b981` primary accent) and `headless = true`.

---

### 7. Troubleshooting

- **Slow first startup**: The first run downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face and builds `.cache/vocab_embeddings.npz`. Subsequent runs load from local cache.
- **Word rejected**: Guesses must be single alphabetic words (`A-Z`) without spaces, numbers, or punctuation.
- **Streamlit Cloud memory limits**: If deploying on a low-RAM tier that experiences out-of-memory restarts during PyTorch model loading, deploy on **Hugging Face Spaces** (16 GB RAM free tier).
