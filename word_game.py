"""Semantic Word Guessing Game — Streamlit UI."""

from __future__ import annotations

import datetime as dt
import html
import math
from typing import Dict, List, Optional

import streamlit as st
from sentence_transformers import SentenceTransformer

from engine import (
    MAX_SEMANTIC_HINTS,
    MIN_GUESSES_FOR_HINT,
    MIN_GUESSES_FOR_LETTER_CLUE,
    MODEL_NAME,
    SEMANTIC_HINT_FLOOR_RANK,
    GuessResult,
    RoundIndex,
    build_letter_clue,
    build_round_index,
    default_stats,
    evaluate_guess,
    get_top_closest_words,
    is_hosted_environment,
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

# ---------------------------------------------------------------------------
# PAGE CONFIG & RESOURCES
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Semantic Word Game",
    page_icon="🧠",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading semantic AI model...")
def load_model() -> SentenceTransformer:
    try:
        return SentenceTransformer(MODEL_NAME, local_files_only=True)
    except Exception:
        return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="Preparing semantic word index...")
def load_vocab_resources():
    model = load_model()
    vocab_words = get_all_curated_words()
    vocab_embeddings = load_or_build_vocab_embeddings(
        model=model,
        words=vocab_words,
        cache_dir=".cache",
        model_name=MODEL_NAME,
    )
    return model, vocab_words, vocab_embeddings


model, VOCAB_WORDS, VOCAB_EMBEDDINGS = load_vocab_resources()

# ---------------------------------------------------------------------------
# STYLING
# ---------------------------------------------------------------------------
TIER_COLORS: Dict[str, str] = {
    "exact": "#10b981",      # Emerald
    "scorching": "#ef4444",  # Fiery red
    "hot": "#f97316",        # Bright orange
    "warm": "#eab308",       # Amber/gold
    "cool": "#38bdf8",       # Sky blue
    "cold": "#64748b",       # Slate
}

TIER_EMOJI: Dict[str, str] = {
    "exact": "🎯",
    "scorching": "🔥",
    "hot": "♨️",
    "warm": "🌤️",
    "cool": "💧",
    "cold": "❄️",
}

st.markdown(
    """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 740px;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.96rem;
    margin-top: -0.5rem;
    margin-bottom: 1rem;
}
.stat-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 1rem;
}
.stat-box {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    padding: 10px 12px;
    text-align: center;
}
.stat-val {
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}
.stat-lbl {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-top: 2px;
}
.guess-card {
    position: relative;
    overflow: hidden;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.10);
    margin-bottom: 7px;
    padding: 10px 14px;
}
.guess-bar {
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    opacity: 0.17;
    pointer-events: none;
    transition: width 0.25s ease;
}
.guess-row {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    z-index: 1;
}
.guess-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}
.guess-word {
    font-weight: 700;
    font-size: 1.02rem;
    color: #f8fafc;
}
.guess-num {
    font-size: 0.75rem;
    color: #94a3b8;
    background: rgba(255, 255, 255, 0.07);
    border-radius: 6px;
    padding: 2px 6px;
}
.hint-tag {
    font-size: 0.72rem;
    font-weight: 600;
    color: #fbbf24;
    background: rgba(251, 191, 36, 0.15);
    border: 1px solid rgba(251, 191, 36, 0.35);
    border-radius: 6px;
    padding: 1px 6px;
}
.guess-right {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-shrink: 0;
    font-size: 0.90rem;
}
.rank-pill {
    font-weight: 700;
    color: #e2e8f0;
    font-variant-numeric: tabular-nums;
}
.temp-pill {
    font-weight: 600;
    min-width: 112px;
    text-align: right;
}
.clue-banner {
    padding: 10px 14px;
    border-radius: 10px;
    background: rgba(251, 191, 36, 0.10);
    border: 1px solid rgba(251, 191, 36, 0.35);
    color: #fde68a;
    margin: 8px 0 12px 0;
    font-size: 0.93rem;
}
.reveal-card {
    padding: 14px 16px;
    border-radius: 12px;
    margin: 10px 0 14px 0;
}
.neighbor-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(195px, 1fr));
    gap: 6px;
    margin-top: 8px;
}
.neighbor-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 10px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.09);
    font-size: 0.86rem;
}
.neighbor-hit {
    border-color: rgba(16, 185, 129, 0.55);
    background: rgba(16, 185, 129, 0.12);
}
@media (max-width: 540px) {
    .stat-strip { grid-template-columns: repeat(2, 1fr); }
    .temp-pill { min-width: auto; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def rank_to_bar_width(rank: int, total_vocab: int) -> int:
    """Convert semantic rank into a perceptually smooth 0-100 bar width."""
    if rank <= 1:
        return 100
    denom = math.log10(max(2, total_vocab))
    pct = 100.0 * (1.0 - (math.log10(rank) / denom))
    return max(6, min(96, int(round(pct))))


def render_guess_card(item: GuessResult, total_vocab: int, is_latest: bool = False) -> str:
    color = TIER_COLORS.get(item.temp_tier, "#64748b")
    width = rank_to_bar_width(item.rank, total_vocab)
    word_safe = html.escape(item.word)
    temp_safe = html.escape(item.temp_label)
    sim_pct = max(0.0, min(100.0, item.similarity * 100.0))

    if item.is_hint:
        badge = "<span class='hint-tag'>💡 HINT</span>"
    elif item.guess_number > 0:
        badge = f"<span class='guess-num'>#{item.guess_number}</span>"
    else:
        badge = ""

    border_style = (
        f"border-left: 4px solid {color}; box-shadow: 0 0 0 1px rgba(255,255,255,0.12);"
        if is_latest
        else f"border-left: 4px solid {color};"
    )

    return (
        f"<div class='guess-card' style='{border_style}'>"
        f"  <div class='guess-bar' style='width:{width}%; background:{color};'></div>"
        f"  <div class='guess-row'>"
        f"    <div class='guess-left'>"
        f"      <span class='guess-word'>{word_safe}</span>"
        f"      {badge}"
        f"    </div>"
        f"    <div class='guess-right'>"
        f"      <span class='rank-pill' title='Similarity: {sim_pct:.1f}%'>Rank #{item.rank}</span>"
        f"      <span class='temp-pill' style='color:{color};'>{temp_safe}</span>"
        f"    </div>"
        f"  </div>"
        f"</div>"
    )


def build_share_summary(
    mode: str,
    won: bool,
    guesses: List[GuessResult],
    hints_used: int,
    daily_date: Optional[str] = None,
) -> str:
    player_guesses = [g for g in guesses if not g.is_hint]
    header = (
        f"🧠 Semantic Word Game — Daily ({daily_date})"
        if mode == "Daily Challenge" and daily_date
        else "🧠 Semantic Word Game — Free Play"
    )
    status = (
        f"Solved in {len(player_guesses)} guesses"
        if won
        else f"Gave up after {len(player_guesses)} guesses"
    )
    if hints_used:
        status += f" ({hints_used} hint{'s' if hints_used != 1 else ''})"
    trail = "".join(TIER_EMOJI.get(g.temp_tier, "⬜") for g in guesses[:20])
    if len(guesses) > 20:
        trail += "…"
    return f"{header}\n{status}\n{trail}"


def get_filtered_pool(difficulty: str, category: str) -> List[str]:
    entries = get_vocab_entries(difficulty=difficulty, category=category)
    words = [w for w, _, _ in entries]
    return words if words else list(VOCAB_WORDS)


def start_new_round(
    mode: str,
    difficulty: str,
    category: str,
    exclude_word: Optional[str] = None,
) -> None:
    today_iso = dt.date.today().isoformat()
    if mode == "Daily Challenge":
        secret = pick_daily_word(VOCAB_WORDS)
        st.session_state.daily_date = today_iso
    else:
        pool = get_filtered_pool(difficulty, category)
        secret = pick_random_word(pool, exclude=exclude_word)
        st.session_state.daily_date = None

    st.session_state.round_index = build_round_index(
        secret_word=secret,
        vocab_words=VOCAB_WORDS,
        vocab_embeddings=VOCAB_EMBEDDINGS,
        model=model,
    )
    st.session_state.guesses = []
    st.session_state.game_won = False
    st.session_state.gave_up = False
    st.session_state.confirm_give_up = False
    st.session_state.letter_clue_level = 0
    st.session_state.semantic_hints_used = 0
    st.session_state.feedback = None
    st.session_state.celebrated = False
    st.session_state.active_mode = mode
    st.session_state.active_difficulty = difficulty
    st.session_state.active_category = category


# ---------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# ---------------------------------------------------------------------------
LOCAL_STATS_ENABLED = not is_hosted_environment()

if "stats" not in st.session_state:
    st.session_state.stats = (
        load_stats(".cache/stats.json") if LOCAL_STATS_ENABLED else default_stats()
    )

if "mode" not in st.session_state:
    st.session_state.mode = "Free Play"
if "difficulty" not in st.session_state:
    st.session_state.difficulty = "All"
if "category" not in st.session_state:
    st.session_state.category = "All"

if "round_index" not in st.session_state:
    start_new_round(
        mode=st.session_state.mode,
        difficulty=st.session_state.difficulty,
        category=st.session_state.category,
    )

# ---------------------------------------------------------------------------
# SIDEBAR (MODES, FILTERS, STATS & GUIDE)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Game Setup")
    selected_mode = st.radio(
        "Mode",
        options=["Free Play", "Daily Challenge"],
        index=0 if st.session_state.mode == "Free Play" else 1,
    )

    if selected_mode == "Free Play":
        diff_options = ["All", "Easy", "Medium", "Hard"]
        selected_diff = st.selectbox(
            "Difficulty",
            options=diff_options,
            index=diff_options.index(st.session_state.difficulty),
        )
        cat_options = ["All"] + get_categories()
        selected_cat = st.selectbox(
            "Category",
            options=cat_options,
            index=cat_options.index(st.session_state.category)
            if st.session_state.category in cat_options
            else 0,
        )
    else:
        selected_diff = "All"
        selected_cat = "All"
        today_str = dt.date.today().isoformat()
        daily_entry = st.session_state.stats.get("daily_history", {}).get(today_str)
        if daily_entry:
            status_txt = "Solved ✅" if daily_entry["won"] else "Revealed 🏳️"
            st.info(
                f"Today's Daily ({today_str}): **{status_txt}** in "
                f"{daily_entry['guesses']} guesses."
            )
        else:
            st.caption(f"Today's Daily Word ({today_str}) is active.")

    # Auto-switch round if mode or filters changed.
    settings_changed = (
        selected_mode != st.session_state.active_mode
        or (
            selected_mode == "Free Play"
            and (
                selected_diff != st.session_state.active_difficulty
                or selected_cat != st.session_state.active_category
            )
        )
    )
    if settings_changed:
        st.session_state.mode = selected_mode
        st.session_state.difficulty = selected_diff
        st.session_state.category = selected_cat
        start_new_round(
            mode=selected_mode,
            difficulty=selected_diff,
            category=selected_cat,
            exclude_word=st.session_state.round_index.secret_word,
        )
        st.rerun()

    st.divider()
    sort_by = st.radio(
        "Sort guesses by",
        options=["Best Rank", "Most Recent"],
        horizontal=True,
    )

    st.divider()
    st.subheader("📊 Lifetime Stats")
    stats = st.session_state.stats
    played = stats.get("games_played", 0)
    won = stats.get("games_won", 0)
    best_g = stats.get("best_guesses")
    st.markdown(
        f"- **Played:** {played} &nbsp;|&nbsp; **Won:** {won}\n"
        f"- **Current Streak:** {stats.get('current_streak', 0)} 🔥\n"
        f"- **Best Streak:** {stats.get('best_streak', 0)} 🏆\n"
        f"- **Fewest Guesses:** {best_g if best_g is not None else '—'}"
    )
    if played > 0 and st.button("Reset Stats", width="stretch"):
        st.session_state.stats = default_stats()
        if LOCAL_STATS_ENABLED:
            save_stats(st.session_state.stats, ".cache/stats.json")
        st.rerun()

    st.divider()
    with st.expander("📖 How to Play"):
        st.markdown(
            """
1. Guess any English word — the AI compares **meaning**, not spelling.
2. **Rank #1** is the secret word. Lower rank = closer meaning!
3. Follow the heat colors from **❄️ COLD** to **🔥 SCORCHING**.
4. Stuck? After 3 guesses you unlock **💡 Semantic Hints** (max 2, never inside Top 25) and **🔍 Subtle Clues** (length/vowels → category → starting letter at 6+ guesses).
            """
        )

# ---------------------------------------------------------------------------
# HEADER & LIVE STATS STRIP
# ---------------------------------------------------------------------------
round_index: RoundIndex = st.session_state.round_index
guesses: List[GuessResult] = st.session_state.guesses
game_over = st.session_state.game_won or st.session_state.gave_up

mode_badge = (
    f"📅 Daily · {dt.date.today().isoformat()}"
    if st.session_state.active_mode == "Daily Challenge"
    else f"🎲 Free Play · {st.session_state.active_difficulty} · {st.session_state.active_category}"
)

st.title("🧠 Semantic Word Game")
st.markdown(
    f"<p class='hero-sub'>Where meaning does the talking &nbsp;·&nbsp; <strong>{html.escape(mode_badge)}</strong></p>",
    unsafe_allow_html=True,
)

is_first_visit = len(guesses) == 0 and st.session_state.stats.get("games_played", 0) == 0
with st.expander("📖 How to Play & About the Game", expanded=is_first_visit):
    st.markdown(
        """
**About the Game**  
Semantic Word Game is an AI meaning-matching puzzle powered by neural text embeddings (`all-MiniLM-L6-v2`). Unlike Wordle, **spelling doesn't matter — meaning does**.

**How It Works**
1. **Guess any word**: Type a single English word and press **Enter**.
2. **Read your Rank**: **Rank `#1`** is the secret word. The lower the rank, the closer your guess is in meaning across our 1,209-word semantic space.
3. **Follow the heat**:
   - ❄️ **COLD** (Rank `501+`) → unrelated topic
   - 💧 **COOL** (Rank `201–500`) → distant connection
   - 🌤️ **WARM** (Rank `61–200`) → right neighborhood
   - ♨️ **HOT** (Rank `16–60`) → very close concept
   - 🔥 **SCORCHING** (Rank `2–15`) → almost there!
   - 🎯 **EXACT MATCH** (Rank `#1`) → you solved it!

**Example Round** *(if the secret word is **ocean**)*:  
`computer` (❄️ #980) → `forest` (💧 #340) → `river` (♨️ #28) → `sea` (🔥 #2) → `ocean` (🎯 #1)

**Modes & Hints**
- **🎲 Free Play**: Filter by Difficulty (`Easy`, `Medium`, `Hard`) and Category in the sidebar.
- **📅 Daily Challenge**: One shared word per day for everyone.
- **💡 Hint & 🔍 Clue**: Unlock after **3 guesses** (max 2 semantic hints, capped outside Top 25; starting-letter clue unlocks after **6 guesses**).
        """
    )

player_guess_count = sum(1 for g in guesses if not g.is_hint)
best_rank = min((g.rank for g in guesses), default=None)
played_total = st.session_state.stats.get("games_played", 0)
won_total = st.session_state.stats.get("games_won", 0)
win_rate = f"{round((won_total / played_total) * 100)}%" if played_total else "—"
streak = st.session_state.stats.get("current_streak", 0)

st.markdown(
    f"""
<div class='stat-strip'>
  <div class='stat-box'>
    <div class='stat-val'>{player_guess_count}</div>
    <div class='stat-lbl'>Guesses</div>
  </div>
  <div class='stat-box'>
    <div class='stat-val'>{f'#{best_rank}' if best_rank is not None else '—'}</div>
    <div class='stat-lbl'>Best Rank</div>
  </div>
  <div class='stat-box'>
    <div class='stat-val'>{streak} 🔥</div>
    <div class='stat-lbl'>Streak</div>
  </div>
  <div class='stat-box'>
    <div class='stat-val'>{win_rate}</div>
    <div class='stat-lbl'>Win Rate</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# GUESS FORM (PRESS ENTER TO SUBMIT + AUTO-CLEAR)
# ---------------------------------------------------------------------------
with st.form("guess_form", clear_on_submit=True):
    col_in, col_btn = st.columns([4, 1], vertical_alignment="bottom")
    with col_in:
        raw_guess = st.text_input(
            "Your guess",
            placeholder="Type any English word and press Enter...",
            disabled=game_over,
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button(
            "Guess",
            type="primary",
            disabled=game_over,
            width="stretch",
        )

if submitted and not game_over:
    tried_words = [g.word for g in guesses]
    status, payload = validate_guess(raw_guess, None, tried_words)
    if status != "ok":
        if status == "duplicate":
            norm = raw_guess.strip().lower()
            existing = next((g for g in guesses if g.word == norm), None)
            if existing:
                st.session_state.feedback = (
                    "info",
                    f"You already tried '{norm}' — it's **Rank #{existing.rank}** ({existing.temp_label}).",
                )
            else:
                st.session_state.feedback = ("info", payload)
        else:
            st.session_state.feedback = ("warning", payload)
    else:
        next_num = player_guess_count + 1
        result = evaluate_guess(
            payload,
            round_index=round_index,
            model=model,
            is_hint=False,
            guess_number=next_num,
        )
        guesses.append(result)
        st.session_state.confirm_give_up = False
        st.session_state.feedback = None

        if result.correct:
            st.session_state.game_won = True
            total_hints = (
                st.session_state.semantic_hints_used
                + st.session_state.letter_clue_level
            )
            record_game_result(
                st.session_state.stats,
                won=True,
                guesses_count=next_num,
                hints_count=total_hints,
                secret_word=round_index.secret_word,
                mode=st.session_state.active_mode,
                daily_date=st.session_state.get("daily_date"),
            )
            if LOCAL_STATS_ENABLED:
                save_stats(st.session_state.stats, ".cache/stats.json")
        st.rerun()

# Show validation feedback if any
if st.session_state.feedback:
    kind, msg = st.session_state.feedback
    if kind == "warning":
        st.warning(msg)
    else:
        st.info(msg)

# ---------------------------------------------------------------------------
# ACTION CONTROLS (HINTS, GIVE UP, NEW WORD)
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    hints_left = max(0, MAX_SEMANTIC_HINTS - st.session_state.semantic_hints_used)
    inside_floor = best_rank is not None and best_rank <= SEMANTIC_HINT_FLOOR_RANK
    hint_locked = player_guess_count < MIN_GUESSES_FOR_HINT
    hint_disabled = game_over or hint_locked or hints_left == 0 or inside_floor

    if hint_locked:
        hint_help = f"Make {MIN_GUESSES_FOR_HINT - player_guess_count} more guess(es) to unlock semantic hints."
    elif inside_floor:
        hint_help = f"You're already in the Top {SEMANTIC_HINT_FLOOR_RANK} — finish the final stretch yourself!"
    elif hints_left == 0:
        hint_help = "All semantic hints used for this round."
    else:
        hint_help = "Gives a modest nudge closer (never reveals Top 25)."

    if st.button(
        f"💡 Hint ({hints_left}/{MAX_SEMANTIC_HINTS})",
        disabled=hint_disabled,
        width="stretch",
        help=hint_help,
    ):
        hint_res = pick_semantic_hint(
            round_index=round_index,
            excluded_words=[g.word for g in guesses],
            best_rank_so_far=best_rank,
        )
        if hint_res:
            guesses.append(hint_res)
            st.session_state.semantic_hints_used += 1
            st.session_state.feedback = (
                "info",
                f"Semantic hint added: **{hint_res.word}** (Rank #{hint_res.rank} · {hint_res.temp_label})",
            )
        else:
            st.session_state.feedback = ("info", "No eligible semantic hints left!")
        st.rerun()

with c2:
    clue_lvl = st.session_state.letter_clue_level
    clue_locked_start = player_guess_count < MIN_GUESSES_FOR_HINT
    clue_locked_letter = clue_lvl == 2 and player_guess_count < MIN_GUESSES_FOR_LETTER_CLUE
    clue_disabled = game_over or clue_lvl >= 3 or clue_locked_start or clue_locked_letter

    if clue_locked_start:
        clue_help = f"Make {MIN_GUESSES_FOR_HINT - player_guess_count} more guess(es) to unlock clues."
    elif clue_locked_letter:
        clue_help = f"Starting letter clue unlocks after {MIN_GUESSES_FOR_LETTER_CLUE} guesses."
    elif clue_lvl >= 3:
        clue_help = "All clues revealed for this round."
    else:
        clue_help = "Reveals length & vowels → category → starting letter."

    if st.button(
        f"🔍 Clue ({clue_lvl}/3)",
        disabled=clue_disabled,
        width="stretch",
        help=clue_help,
    ):
        st.session_state.letter_clue_level += 1
        st.session_state.feedback = None
        st.rerun()

with c3:
    if not st.session_state.confirm_give_up:
        if st.button("🏳️ Give Up", disabled=game_over, width="stretch"):
            st.session_state.confirm_give_up = True
            st.rerun()
    else:
        if st.button("Confirm Give Up?", type="primary", disabled=game_over, width="stretch"):
            st.session_state.gave_up = True
            st.session_state.confirm_give_up = False
            total_hints = (
                st.session_state.semantic_hints_used
                + st.session_state.letter_clue_level
            )
            record_game_result(
                st.session_state.stats,
                won=False,
                guesses_count=player_guess_count,
                hints_count=total_hints,
                secret_word=round_index.secret_word,
                mode=st.session_state.active_mode,
                daily_date=st.session_state.get("daily_date"),
            )
            if LOCAL_STATS_ENABLED:
                save_stats(st.session_state.stats, ".cache/stats.json")
            st.rerun()

with c4:
    new_btn_label = (
        "🎲 Play Free Play"
        if st.session_state.active_mode == "Daily Challenge"
        else "🔁 New Word"
    )
    if st.button(new_btn_label, width="stretch"):
        if st.session_state.active_mode == "Daily Challenge":
            st.session_state.mode = "Free Play"
        start_new_round(
            mode=st.session_state.mode,
            difficulty=st.session_state.difficulty,
            category=st.session_state.category,
            exclude_word=round_index.secret_word,
        )
        st.rerun()

# Persistent Letter Clue Banner (fixed so it never disappears on next guess!)
if st.session_state.letter_clue_level > 0 and not game_over:
    word_cat, _ = get_word_metadata(round_index.secret_word)
    clue_text = build_letter_clue(
        round_index.secret_word,
        st.session_state.letter_clue_level,
        category=word_cat,
    )
    st.markdown(
        f"<div class='clue-banner'>🔤 <strong>{html.escape(clue_text)}</strong></div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# WIN / GIVE UP BANNER & SEMANTIC NEIGHBORHOOD EXPLORER
# ---------------------------------------------------------------------------
if st.session_state.game_won:
    if not st.session_state.celebrated:
        st.balloons()
        st.session_state.celebrated = True
    word_cat, word_diff = get_word_metadata(round_index.secret_word)
    total_hints = st.session_state.semantic_hints_used + st.session_state.letter_clue_level
    st.success(
        f"🎯 **You got it!** The secret word was **{round_index.secret_word.upper()}** "
        f"({word_cat} · {word_diff.title()}) — solved in **{player_guess_count}** "
        f"guess{'es' if player_guess_count != 1 else ''}"
        + (f" with {total_hints} hint{'s' if total_hints != 1 else ''}." if total_hints else " with no hints!")
    )

elif st.session_state.gave_up:
    word_cat, word_diff = get_word_metadata(round_index.secret_word)
    st.error(
        f"🏳️ The secret word was **{round_index.secret_word.upper()}** "
        f"({word_cat} · {word_diff.title()})."
    )

if game_over:
    total_hints = st.session_state.semantic_hints_used + st.session_state.letter_clue_level
    share_txt = build_share_summary(
        mode=st.session_state.active_mode,
        won=st.session_state.game_won,
        guesses=guesses,
        hints_used=total_hints,
        daily_date=st.session_state.get("daily_date"),
    )
    with st.expander("📋 Share Result & Explore Closest Words", expanded=True):
        st.caption("Copy your result summary:")
        st.code(share_txt, language=None)
        st.caption(f"Top 15 closest words to **{round_index.secret_word}**:")
        guessed_set = {g.word for g in guesses}
        neighbors = get_top_closest_words(round_index, top_n=15)
        cells = []
        for n in neighbors:
            hit_cls = " neighbor-hit" if n.word in guessed_set else ""
            emoji = TIER_EMOJI.get(n.temp_tier, "")
            cells.append(
                f"<div class='neighbor-item{hit_cls}'>"
                f"  <span><strong>#{n.rank}</strong> {html.escape(n.word)}</span>"
                f"  <span>{emoji} {n.similarity * 100:.0f}%</span>"
                f"</div>"
            )
        st.markdown(f"<div class='neighbor-grid'>{''.join(cells)}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# GUESS DISPLAY (LATEST SPOTLIGHT + SORTED LIST)
# ---------------------------------------------------------------------------
if guesses:
    latest = guesses[-1]
    st.markdown("**Latest Entry**")
    st.markdown(
        render_guess_card(latest, round_index.total_vocab, is_latest=True),
        unsafe_allow_html=True,
    )

    if sort_by == "Best Rank":
        ordered = sorted(guesses, key=lambda g: (g.rank, -g.similarity, g.guess_number))
        list_title = f"All Guesses ({len(guesses)}) — Sorted by Closest Rank"
    else:
        ordered = list(reversed(guesses))
        list_title = f"All Guesses ({len(guesses)}) — Most Recent First"

    st.markdown(f"**{list_title}**")
    cards_html = "".join(
        render_guess_card(g, round_index.total_vocab, is_latest=False)
        for g in ordered
    )
    st.markdown(cards_html, unsafe_allow_html=True)
else:
    st.caption(
        "💡 Start with broad words like *nature*, *food*, *emotion*, *technology*, or *city* "
        "to narrow down the semantic neighborhood."
    )
