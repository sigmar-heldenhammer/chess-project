"""Shared dispatch for optional game-start actions."""

from collections.abc import Iterable


def perform_new_game_actions(participants: Iterable[object]) -> None:
    """Notify each distinct hook owner once, without traversing child objects."""
    notified = set()
    for participant in participants:
        new_game = getattr(participant, "new_game", None)
        if callable(new_game):
            # Wrappers can forward the same owner's bound method.
            owner = getattr(new_game, "__self__", participant)
            if id(owner) not in notified:
                new_game()
                notified.add(id(owner))
