"""Free typing: turning a stream of classified frames into typed letters.

The stabilizer (CLAUDE.md 6.4) decides when one *target* letter has been
shown. Typing has no target, so this decides when *some* letter is meant, by
the same rule minus the target: a letter is typed once it is predicted with
confidence at or above the threshold for ``hold_frames`` consecutive frames.
Two consequences shape the rest:

* Moving from one letter to the next passes through handshapes that look like
  other letters for a frame or two. The full hold filters them out.
* A letter held after it was typed must not be typed again every
  ``hold_frames`` frames. To type it twice the hand has to let go first:
  ``release_frames`` frames that are not that letter, or a pause between
  frames of ``release_gap_seconds``. The browser sends nothing while no hand
  is in view, so a pause means the hand left the frame.

Pure logic, no I/O; time comes in as an argument so tests can drive it.
"""

from __future__ import annotations

from dataclasses import dataclass

RELEASE_FRAMES = 3
"""About 0.2 s at 15 Hz: longer than a stray misclassified frame, shorter than
a deliberate change of handshape."""
RELEASE_GAP_SECONDS = 0.5
"""Over seven frame intervals at 15 Hz: a hand that left the camera's view."""


@dataclass(frozen=True, slots=True)
class TypingState:
    """Outcome of one frame.

    ``candidate`` is the letter whose hold this frame advanced, if any;
    ``typed`` is set on the single frame that completes a hold.
    """

    candidate: str | None
    hold_progress: float
    typed: str | None = None


class LetterTyper:
    """Turns classified frames into typed letters, one connection's worth.

    Not thread-safe and not shareable: one instance per WebSocket session.
    """

    def __init__(
        self,
        *,
        confidence_threshold: float,
        hold_frames: int,
        release_frames: int = RELEASE_FRAMES,
        release_gap_seconds: float = RELEASE_GAP_SECONDS,
    ) -> None:
        if hold_frames < 1:
            raise ValueError("hold_frames must be at least 1")
        if release_frames < 1:
            raise ValueError("release_frames must be at least 1")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be within [0, 1]")

        self._threshold = confidence_threshold
        self._hold_frames = hold_frames
        self._release_frames = release_frames
        self._release_gap = release_gap_seconds

        self._run_label: str | None = None
        self._run = 0
        self._last_typed: str | None = None
        self._released = True
        self._misses = 0
        self._last_at: float | None = None

    def update(self, prediction: str, confidence: float, *, at: float) -> TypingState:
        """Feed one classified frame received at ``at`` seconds (monotonic)."""
        if self._last_at is not None and at - self._last_at >= self._release_gap:
            # The hand was out of view: whatever was held is let go.
            self._released = True
            self._reset_run()
        self._last_at = at

        label = prediction if confidence >= self._threshold else None
        self._track_release(label)

        if label is None:
            self._reset_run()
            return TypingState(candidate=None, hold_progress=0.0)
        if label != self._run_label:
            self._run_label, self._run = label, 0
        if label == self._last_typed and not self._released:
            # Still holding the letter just typed; it waits for a release.
            return TypingState(candidate=None, hold_progress=0.0)

        self._run += 1
        if self._run < self._hold_frames:
            return TypingState(candidate=label, hold_progress=self._run / self._hold_frames)

        self._last_typed, self._released, self._misses = label, False, 0
        self._reset_run()
        return TypingState(candidate=label, hold_progress=1.0, typed=label)

    def _track_release(self, label: str | None) -> None:
        if self._released or self._last_typed is None:
            return
        if label == self._last_typed:
            self._misses = 0
            return
        self._misses += 1
        self._released = self._misses >= self._release_frames

    def _reset_run(self) -> None:
        self._run_label, self._run = None, 0
