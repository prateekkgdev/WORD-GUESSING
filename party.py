"""Thread-safe multiplayer Party Room store for Semantic Word Game."""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

# Omit ambiguous characters (0, O, 1, I, L) for easy voice/chat sharing.
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
MAX_PLAYERS_PER_PARTY = 20
STALE_ROOM_TTL_SECONDS = 6 * 3600  # 6 hours


@dataclass
class PlayerState:
    """Per-player state inside a PartyRoom for the current round."""

    player_id: str
    name: str
    is_host: bool = False
    joined_at: float = field(default_factory=time.time)
    guesses_count: int = 0
    hints_used: int = 0
    best_rank: Optional[int] = None
    latest_temp_label: str = "—"
    latest_temp_tier: str = "cold"
    solved: bool = False
    solved_at: Optional[float] = None
    gave_up: bool = False


@dataclass
class PartyRoom:
    """Shared multiplayer room state."""

    code: str
    host_id: str
    difficulty: str = "All"
    category: str = "All"
    status: str = "waiting"  # "waiting" | "playing"
    round_number: int = 0
    secret_word: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    players: Dict[str, PlayerState] = field(default_factory=dict)


def normalize_party_code(raw_code: str) -> str:
    """Clean and uppercase a user-entered party code."""
    return "".join(ch for ch in raw_code.strip().upper() if ch.isalnum())


def normalize_player_name(raw_name: str) -> str:
    """Trim and normalize a player display name."""
    cleaned = " ".join(raw_name.strip().split())
    return cleaned[:24]


class PartyStore:
    """In-memory, thread-safe store managing active party rooms."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rooms: Dict[str, PartyRoom] = {}

    def _prune_stale_locked(self, now: Optional[float] = None) -> None:
        cutoff = (now or time.time()) - STALE_ROOM_TTL_SECONDS
        stale_codes = [
            code for code, room in self._rooms.items() if room.updated_at < cutoff
        ]
        for code in stale_codes:
            del self._rooms[code]

    def _generate_unique_code_locked(self, length: int = 6) -> str:
        for _ in range(50):
            code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(length))
            if code not in self._rooms:
                return code
        raise RuntimeError("Unable to allocate a unique party code.")

    def create_room(
        self,
        host_id: str,
        host_name: str,
        difficulty: str = "All",
        category: str = "All",
    ) -> Tuple[bool, str, Optional[PartyRoom]]:
        """Create a new party room in 'waiting' lobby state."""
        clean_name = normalize_player_name(host_name)
        if not clean_name:
            return False, "Please enter your name first.", None

        with self._lock:
            self._prune_stale_locked()
            code = self._generate_unique_code_locked()
            now = time.time()
            host_player = PlayerState(
                player_id=host_id,
                name=clean_name,
                is_host=True,
                joined_at=now,
            )
            room = PartyRoom(
                code=code,
                host_id=host_id,
                difficulty=difficulty,
                category=category,
                status="waiting",
                round_number=0,
                secret_word="",
                created_at=now,
                updated_at=now,
                players={host_id: host_player},
            )
            self._rooms[code] = room
            return True, code, room

    def join_room(
        self,
        raw_code: str,
        player_id: str,
        player_name: str,
    ) -> Tuple[bool, str, Optional[PartyRoom]]:
        """Join an existing party room by code."""
        code = normalize_party_code(raw_code)
        clean_name = normalize_player_name(player_name)
        if not clean_name:
            return False, "Please enter your name first.", None
        if not code:
            return False, "Enter a party code to join.", None

        with self._lock:
            self._prune_stale_locked()
            room = self._rooms.get(code)
            if room is None:
                return False, f"No active party found with code '{code}'.", None

            if player_id in room.players:
                room.players[player_id].name = clean_name
                room.updated_at = time.time()
                return True, f"Rejoined party {code}.", room

            if len(room.players) >= MAX_PLAYERS_PER_PARTY:
                return False, f"Party {code} is full (max {MAX_PLAYERS_PER_PARTY} players).", None

            now = time.time()
            room.players[player_id] = PlayerState(
                player_id=player_id,
                name=clean_name,
                is_host=False,
                joined_at=now,
            )
            room.updated_at = now
            return True, f"Joined party {code}!", room

    def get_room(self, raw_code: str) -> Optional[PartyRoom]:
        """Return a PartyRoom by code if it exists."""
        code = normalize_party_code(raw_code)
        with self._lock:
            self._prune_stale_locked()
            return self._rooms.get(code)

    def start_round(
        self,
        code: str,
        requester_id: str,
        word_picker: Callable[[str, str, Optional[str]], str],
        difficulty: Optional[str] = None,
        category: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Start or advance to the next round (host only)."""
        norm_code = normalize_party_code(code)
        with self._lock:
            room = self._rooms.get(norm_code)
            if room is None:
                return False, "Party room no longer exists."
            if room.host_id != requester_id:
                return False, "Only the party host can start a round."

            if difficulty is not None:
                room.difficulty = difficulty
            if category is not None:
                room.category = category

            prev_secret = room.secret_word or None
            room.secret_word = word_picker(room.difficulty, room.category, prev_secret)
            room.round_number += 1
            room.status = "playing"
            room.updated_at = time.time()

            for p in room.players.values():
                p.guesses_count = 0
                p.hints_used = 0
                p.best_rank = None
                p.latest_temp_label = "—"
                p.latest_temp_tier = "cold"
                p.solved = False
                p.solved_at = None
                p.gave_up = False

            return True, f"Round {room.round_number} started!"

    def update_player_progress(
        self,
        code: str,
        player_id: str,
        guesses_count: int,
        hints_used: int,
        best_rank: Optional[int],
        latest_temp_label: str,
        latest_temp_tier: str,
        solved: bool,
        gave_up: bool,
    ) -> None:
        """Update a player's current round progress inside a party room."""
        norm_code = normalize_party_code(code)
        with self._lock:
            room = self._rooms.get(norm_code)
            if room is None or player_id not in room.players:
                return
            p = room.players[player_id]
            p.guesses_count = guesses_count
            p.hints_used = hints_used
            p.best_rank = best_rank
            p.latest_temp_label = latest_temp_label
            p.latest_temp_tier = latest_temp_tier
            if solved and not p.solved:
                p.solved = True
                p.solved_at = time.time()
            p.gave_up = gave_up
            room.updated_at = time.time()

    def leave_room(self, code: str, player_id: str) -> None:
        """Remove a player from a room; transfer host or delete empty room."""
        norm_code = normalize_party_code(code)
        with self._lock:
            room = self._rooms.get(norm_code)
            if room is None:
                return
            room.players.pop(player_id, None)
            if not room.players:
                del self._rooms[norm_code]
                return

            if room.host_id == player_id:
                next_host = min(room.players.values(), key=lambda p: p.joined_at)
                next_host.is_host = True
                room.host_id = next_host.player_id
            room.updated_at = time.time()

    def get_leaderboard_snapshot(self, code: str) -> Optional[Dict]:
        """Return a thread-safe snapshot of room metadata and sorted players."""
        norm_code = normalize_party_code(code)
        with self._lock:
            room = self._rooms.get(norm_code)
            if room is None:
                return None

            def sort_key(p: PlayerState):
                if p.solved:
                    return (0, p.guesses_count, p.hints_used, p.solved_at or 0.0)
                if not p.gave_up:
                    rank_val = p.best_rank if p.best_rank is not None else 10**9
                    return (1, rank_val, p.guesses_count, p.joined_at)
                return (2, p.guesses_count, p.joined_at, 0.0)

            sorted_players = sorted(room.players.values(), key=sort_key)
            # Shallow copies of player state for safe rendering outside the lock.
            player_rows = [
                PlayerState(
                    player_id=p.player_id,
                    name=p.name,
                    is_host=p.is_host,
                    joined_at=p.joined_at,
                    guesses_count=p.guesses_count,
                    hints_used=p.hints_used,
                    best_rank=p.best_rank,
                    latest_temp_label=p.latest_temp_label,
                    latest_temp_tier=p.latest_temp_tier,
                    solved=p.solved,
                    solved_at=p.solved_at,
                    gave_up=p.gave_up,
                )
                for p in sorted_players
            ]
            return {
                "code": room.code,
                "host_id": room.host_id,
                "difficulty": room.difficulty,
                "category": room.category,
                "status": room.status,
                "round_number": room.round_number,
                "secret_word": room.secret_word,
                "players": player_rows,
            }
