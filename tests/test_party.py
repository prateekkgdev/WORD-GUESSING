"""Unit tests for multiplayer PartyStore in party.py."""

from __future__ import annotations

import time

from party import (
    MAX_PLAYERS_PER_PARTY,
    STALE_ROOM_TTL_SECONDS,
    PartyStore,
    normalize_party_code,
    normalize_player_name,
)


def _dummy_picker(difficulty: str, category: str, exclude: str | None) -> str:
    return "mountain" if exclude == "ocean" else "ocean"


def test_normalization_helpers():
    assert normalize_party_code("  k7-m4 xp ") == "K7M4XP"
    assert normalize_player_name("   Alice   Bob   ") == "Alice Bob"
    assert len(normalize_player_name("A" * 40)) == 24


def test_create_join_and_validation():
    store = PartyStore()

    ok, msg, room = store.create_room("p1", "   ")
    assert not ok and room is None and "name" in msg.lower()

    ok, code, room = store.create_room("p1", "Alice", difficulty="Easy", category="Nature & Weather")
    assert ok and room is not None and len(code) == 6
    assert room.host_id == "p1"
    assert room.status == "waiting"

    ok, msg, joined = store.join_room(code.lower(), "p2", "Bob")
    assert ok and joined is not None
    assert len(joined.players) == 2

    ok, msg, missing = store.join_room("ZZZZZZ", "p3", "Charlie")
    assert not ok and missing is None


def test_start_round_leaderboard_and_next_round():
    store = PartyStore()
    _, code, _ = store.create_room("p1", "Alice")
    store.join_room(code, "p2", "Bob")

    # Non-host cannot start
    ok, _ = store.start_round(code, "p2", _dummy_picker)
    assert not ok

    # Host starts round 1
    ok, _ = store.start_round(code, "p1", _dummy_picker)
    assert ok
    snap = store.get_leaderboard_snapshot(code)
    assert snap is not None
    assert snap["status"] == "playing"
    assert snap["round_number"] == 1
    assert snap["secret_word"] == "ocean"

    # Bob solves in 4 guesses, Alice is still guessing at rank 12
    store.update_player_progress(code, "p1", 6, 0, 12, "🔥 SCORCHING", "scorching", False, False)
    store.update_player_progress(code, "p2", 4, 1, 1, "🎯 EXACT MATCH", "exact", True, False)

    snap = store.get_leaderboard_snapshot(code)
    assert [p.name for p in snap["players"]] == ["Bob", "Alice"]
    assert snap["players"][0].solved is True

    # Host advances to next round -> resets progress & picks different word
    ok, _ = store.start_round(code, "p1", _dummy_picker)
    assert ok
    snap2 = store.get_leaderboard_snapshot(code)
    assert snap2["round_number"] == 2
    assert snap2["secret_word"] == "mountain"
    assert all(p.guesses_count == 0 and not p.solved for p in snap2["players"])


def test_host_transfer_and_empty_cleanup():
    store = PartyStore()
    _, code, _ = store.create_room("p1", "Alice")
    store.join_room(code, "p2", "Bob")

    store.leave_room(code, "p1")
    snap = store.get_leaderboard_snapshot(code)
    assert snap is not None
    assert snap["host_id"] == "p2"
    assert snap["players"][0].is_host is True

    store.leave_room(code, "p2")
    assert store.get_room(code) is None


def test_capacity_and_stale_room_pruning():
    store = PartyStore()
    _, code, room = store.create_room("p0", "Host")
    for i in range(1, MAX_PLAYERS_PER_PARTY):
        ok, _, _ = store.join_room(code, f"p{i}", f"Player{i}")
        assert ok
    ok, msg, _ = store.join_room(code, "extra", "Extra")
    assert not ok and "full" in msg.lower()

    # Backdate room activity beyond TTL and verify pruning
    room.updated_at = time.time() - STALE_ROOM_TTL_SECONDS - 10
    assert store.get_room(code) is None
