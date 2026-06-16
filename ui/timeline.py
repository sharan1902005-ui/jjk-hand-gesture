from dataclasses import dataclass
from enum import Enum

from ui.animation import clamp01, ease_in_out


class DomainState(Enum):
    NORMAL = "NORMAL"
    OPENING = "OPENING"
    REVEAL = "REVEAL"
    ACTIVE = "ACTIVE"
    CLASH = "CLASH"
    CLOSING = "CLOSING"


OPENING_DURATION = 1.0
REVEAL_DURATION = 1.0
CLOSING_DURATION = 1.0


@dataclass
class TimelineFrame:
    state: DomainState
    state_elapsed: float
    domain_elapsed: float
    progress: float
    opening: float
    reveal: float
    active: float
    closing: float

    def as_dict(self):
        return {
            "state": self.state,
            "state_elapsed": self.state_elapsed,
            "domain_elapsed": self.domain_elapsed,
            "progress": self.progress,
            "opening": self.opening,
            "reveal": self.reveal,
            "active": self.active,
            "closing": self.closing,
        }


class TimelineController:
    def __init__(
        self,
        opening_duration=OPENING_DURATION,
        reveal_duration=REVEAL_DURATION,
        closing_duration=CLOSING_DURATION,
        clash_duration=1.8,
    ):
        self.opening_duration = opening_duration
        self.reveal_duration = reveal_duration
        self.closing_duration = closing_duration
        self.clash_duration = clash_duration
        self.state = DomainState.NORMAL
        self.state_start_time = 0.0
        self.elapsed_time = 0.0
        self.transition_progress = 0.0

    def enter(self, state, now):
        self.state = state
        self.state_start_time = now
        self.elapsed_time = 0.0
        self.transition_progress = 0.0

    def reset(self):
        self.state = DomainState.NORMAL
        self.state_start_time = 0.0
        self.elapsed_time = 0.0
        self.transition_progress = 0.0

    def duration_for(self, state=None):
        state = state or self.state
        if state == DomainState.OPENING:
            return self.opening_duration
        if state == DomainState.REVEAL:
            return self.reveal_duration
        if state == DomainState.CLASH:
            return self.clash_duration
        if state == DomainState.CLOSING:
            return self.closing_duration
        return 1.0

    def update(self, now):
        self.elapsed_time = max(0.0, now - self.state_start_time)
        self.transition_progress = ease_in_out(clamp01(self.elapsed_time / max(0.001, self.duration_for())))
        return self.transition_progress

    def snapshot(self, now, domain_started_at):
        state_elapsed = max(0.0, now - self.state_start_time)
        progress = ease_in_out(clamp01(state_elapsed / max(0.001, self.duration_for())))
        domain_elapsed = max(0.0, now - domain_started_at)
        closing = progress if self.state == DomainState.CLOSING else 0.0
        reveal = progress if self.state == DomainState.REVEAL else (
            1.0 if self.state in (DomainState.ACTIVE, DomainState.CLASH, DomainState.CLOSING) else 0.0
        )

        return TimelineFrame(
            state=self.state,
            state_elapsed=state_elapsed,
            domain_elapsed=domain_elapsed,
            progress=progress,
            opening=progress if self.state == DomainState.OPENING else 1.0,
            reveal=reveal,
            active=1.0 if self.state == DomainState.ACTIVE else 0.0,
            closing=closing,
        ).as_dict()
