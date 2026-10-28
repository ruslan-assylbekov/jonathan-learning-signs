"""Free typing: when a stream of frames becomes a typed letter."""

from __future__ import annotations

import pytest

from app.domain.gesture.typing import LetterTyper, TypingState

FRAME = 1 / 15
HOLD = 3


class Clock:
    """Feeds frames at the browser's 15 Hz unless told to pause."""

    def __init__(self, typer: LetterTyper) -> None:
        self.typer = typer
        self.now = 0.0

    def show(self, label: str, times: int = 1, confidence: float = 0.9) -> list[TypingState]:
        states = []
        for _ in range(times):
            self.now += FRAME
            states.append(self.typer.update(label, confidence, at=self.now))
        return states

    def pause(self, seconds: float) -> None:
        self.now += seconds


def typed(states: list[TypingState]) -> list[str]:
    return [state.typed for state in states if state.typed is not None]


@pytest.fixture
def clock() -> Clock:
    return Clock(LetterTyper(confidence_threshold=0.7, hold_frames=HOLD))


def test_a_held_letter_is_typed_once_on_the_last_frame_of_the_hold(clock: Clock) -> None:
    states = clock.show("А", HOLD)

    assert [state.typed for state in states] == [None, None, "А"]
    assert [state.hold_progress for state in states] == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_holding_on_does_not_type_the_letter_again(clock: Clock) -> None:
    states = clock.show("А", HOLD * 4)

    assert typed(states) == ["А"]
    assert all(state.candidate is None for state in states[HOLD:])


def test_a_stray_frame_while_holding_is_not_a_release(clock: Clock) -> None:
    states = clock.show("А", HOLD) + clock.show("Б") + clock.show("А", HOLD * 2)

    assert typed(states) == ["А"]


def test_letting_go_allows_the_same_letter_twice(clock: Clock) -> None:
    states = clock.show("А", HOLD) + clock.show("Б", 3, confidence=0.2) + clock.show("А", HOLD)

    assert typed(states) == ["А", "А"]


def test_the_hand_leaving_the_frame_is_a_release(clock: Clock) -> None:
    states = clock.show("А", HOLD)
    clock.pause(0.6)
    states += clock.show("А", HOLD)

    assert typed(states) == ["А", "А"]


def test_moving_to_another_letter_types_it_without_a_pause(clock: Clock) -> None:
    states = clock.show("А", HOLD) + clock.show("Б", HOLD)

    assert typed(states) == ["А", "Б"]


def test_a_transition_shorter_than_the_hold_types_nothing(clock: Clock) -> None:
    states = clock.show("А", HOLD - 1) + clock.show("Б") + clock.show("В", HOLD - 1)

    assert typed(states) == []


def test_a_low_confidence_frame_breaks_the_hold(clock: Clock) -> None:
    states = clock.show("А", HOLD - 1) + clock.show("А", confidence=0.5) + clock.show("А", HOLD - 1)

    assert typed(states) == []
    assert states[HOLD - 1].candidate is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confidence_threshold": 0.7, "hold_frames": 0},
        {"confidence_threshold": 1.5, "hold_frames": 3},
        {"confidence_threshold": 0.7, "hold_frames": 3, "release_frames": 0},
    ],
)
def test_nonsense_settings_are_refused(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        LetterTyper(**kwargs)  # type: ignore[arg-type]
