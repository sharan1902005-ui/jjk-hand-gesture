import random

import cv2
import numpy as np


CLASH_DURATION = 1.8


DOMAIN_COLORS = {
    "InfiniteVoid": (255, 205, 70),
    "MalevolentShrine": (20, 30, 255),
    "HollowPurple": (255, 45, 235),
}


DOMAIN_LABELS = {
    "InfiniteVoid": "INFINITE VOID",
    "MalevolentShrine": "MALEVOLENT SHRINE",
    "HollowPurple": "HOLLOW PURPLE",
}


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _ease_out(value):
    value = _clamp(value)
    return 1.0 - pow(1.0 - value, 3)


def _ease_in_out(value):
    value = _clamp(value)
    return value * value * (3.0 - 2.0 * value)


class DomainClashController:
    def __init__(self, duration=CLASH_DURATION):
        self.duration = duration
        self.from_domain = None
        self.to_domain = None
        self.started_at = 0.0

    @property
    def active(self):
        return self.from_domain is not None and self.to_domain is not None

    def start(self, from_domain, to_domain, now):
        self.from_domain = from_domain
        self.to_domain = to_domain
        self.started_at = now

    def clear(self):
        self.from_domain = None
        self.to_domain = None
        self.started_at = 0.0

    def timeline(self, now):
        elapsed = max(0.0, now - self.started_at)
        progress = _clamp(elapsed / max(0.001, self.duration))

        return {
            "elapsed": elapsed,
            "progress": progress,
            "stage1": _ease_out(_clamp(progress / 0.20)),
            "stage2": _ease_in_out(_clamp((progress - 0.18) / 0.24)),
            "stage3": _ease_in_out(_clamp((progress - 0.38) / 0.24)),
            "stage4": _ease_in_out(_clamp((progress - 0.62) / 0.18)),
            "stage5": _ease_out(_clamp((progress - 0.78) / 0.22)),
        }

    def finished(self, now):
        return self.active and now - self.started_at >= self.duration


class DomainClashRenderer:
    def __init__(self, color_map=None):
        self.color_map = color_map or DOMAIN_COLORS

    def render(self, frame, from_domain, to_domain, timeline, particle_system=None):
        height, width = frame.shape[:2]
        center = (width // 2, height // 2)
        elapsed = timeline["elapsed"]
        p = timeline["progress"]
        split = timeline["stage2"]
        streams = timeline["stage3"]
        collision = timeline["stage4"]
        takeover = timeline["stage5"]

        from_color = self.color_map.get(from_domain, (255, 255, 255))
        to_color = self.color_map.get(to_domain, (255, 255, 255))

        self._draw_split_wash(frame, from_domain, to_domain, from_color, to_color, split, takeover, elapsed)
        self._draw_domain_motif(frame, from_domain, (int(width * 0.27), center[1]), from_color, elapsed, 1.0 - takeover)
        self._draw_domain_motif(frame, to_domain, (int(width * (0.73 - 0.23 * takeover)), center[1]), to_color, elapsed, 0.35 + 0.65 * max(split, takeover))

        self._draw_energy_streams(frame, from_color, to_color, center, elapsed, streams, collision)
        if particle_system is not None and streams > 0.05 and random.random() < 0.7:
            self.spawn_particles(particle_system, width, height, from_color, to_color, streams)

        if collision > 0:
            flash_alpha = np.sin(collision * np.pi)
            flash = np.full_like(frame, 255)
            cv2.addWeighted(flash, 0.42 * flash_alpha, frame, 1.0, 0, dst=frame)
            self._draw_clash_text(frame, collision)

        if takeover > 0:
            takeover_layer = np.zeros_like(frame)
            takeover_layer[:, :] = to_color
            cv2.addWeighted(takeover_layer, 0.20 * takeover, frame, 1.0, 0, dst=frame)

        return int((4 + 18 * np.sin(p * np.pi) ** 2) * max(collision, streams * 0.35))

    def spawn_particles(self, particle_system, width, height, from_color, to_color, intensity):
        center_x = width / 2
        center_y = height / 2
        for side, color in ((-1, from_color), (1, to_color)):
            angle = random.uniform(-0.65, 0.65) + (0 if side < 0 else np.pi)
            x = center_x + side * random.uniform(width * 0.28, width * 0.48)
            y = center_y + random.uniform(-height * 0.32, height * 0.32)
            speed = random.uniform(260, 620) * intensity
            dx = center_x - x
            dy = center_y - y
            dist = max(1.0, np.hypot(dx, dy))
            particle_system.spawn(
                x=x,
                y=y,
                vx=(dx / dist) * speed + np.cos(angle) * 20,
                vy=(dy / dist) * speed + np.sin(angle) * 20,
                size=random.uniform(1.2, 3.8),
                color=color,
                alpha=random.uniform(0.55, 0.95) * intensity,
                life=random.uniform(0.35, 0.75),
                glow=True,
                behavior="streak",
                drag=0.998,
                trail_length=random.randint(8, 16),
            )

    def _draw_split_wash(self, frame, from_domain, to_domain, from_color, to_color, split, takeover, elapsed):
        height, width = frame.shape[:2]
        split_x = int(width * (0.50 + 0.04 * np.sin(elapsed * 6.0) * split))
        left = np.zeros_like(frame)
        right = np.zeros_like(frame)
        left[:, :split_x] = from_color
        right[:, split_x:] = to_color

        cv2.addWeighted(left, 0.18 * (1.0 - takeover), frame, 1.0, 0, dst=frame)
        cv2.addWeighted(right, 0.12 + 0.14 * split + 0.18 * takeover, frame, 1.0, 0, dst=frame)

        if split > 0.05:
            cv2.line(frame, (split_x, 0), (split_x, height), (245, 245, 255), max(1, int(4 * split)), cv2.LINE_AA)

    def _draw_domain_motif(self, frame, domain, center, color, elapsed, alpha):
        alpha = _clamp(alpha)
        if alpha <= 0:
            return

        if domain == "InfiniteVoid":
            for index in range(4):
                radius = int(42 + index * 34 + 8 * np.sin(elapsed * 2.0 + index))
                motif_color = tuple(int(channel * alpha * (0.45 + index * 0.12)) for channel in color)
                cv2.ellipse(frame, center, (radius, max(12, radius // 2)), elapsed * 35 + index * 20, 0, 280, motif_color, 2, cv2.LINE_AA)
            cv2.circle(frame, center, int(44 * alpha + 18), (0, 0, 0), -1, cv2.LINE_AA)
        elif domain == "MalevolentShrine":
            for index in range(7):
                y = int(center[1] - 110 + index * 32 + np.sin(elapsed * 2 + index) * 6)
                x1 = int(center[0] - 150 + index * 8)
                x2 = int(center[0] + 120 - index * 5)
                slash_color = tuple(int(channel * alpha) for channel in color)
                cv2.line(frame, (x1, y), (x2, y - 70), slash_color, 2, cv2.LINE_AA)
            cv2.rectangle(frame, (center[0] - 72, center[1] + 40), (center[0] + 72, center[1] + 70), tuple(int(c * alpha) for c in color), 2)
        else:
            radius = int(44 + 22 * np.sin(elapsed * 4.0) ** 2)
            glow = np.zeros_like(frame)
            cv2.circle(glow, center, radius * 3, color, -1, cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), 19)
            cv2.addWeighted(glow, 0.18 * alpha, frame, 1.0, 0, dst=frame)
            cv2.circle(frame, center, radius, tuple(int(channel * alpha) for channel in color), -1, cv2.LINE_AA)

    def _draw_energy_streams(self, frame, from_color, to_color, center, elapsed, streams, collision):
        if streams <= 0:
            return

        height, width = frame.shape[:2]
        rng = random.Random(int(elapsed * 40))
        for side, color in ((-1, from_color), (1, to_color)):
            for _ in range(18):
                y = rng.randint(int(height * 0.16), int(height * 0.84))
                x = 0 if side < 0 else width
                bend = rng.randint(-80, 80)
                target = (center[0] + rng.randint(-24, 24), center[1] + bend)
                start = (x, y)
                stream_color = tuple(int(channel * streams * rng.uniform(0.45, 0.95)) for channel in color)
                cv2.line(frame, start, target, stream_color, 1, cv2.LINE_AA)

        if collision > 0:
            radius = int(24 + 120 * collision)
            cv2.circle(frame, center, radius, (255, 245, 255), max(2, int(5 * collision)), cv2.LINE_AA)

    def _draw_clash_text(self, frame, collision):
        height, width = frame.shape[:2]
        alpha = np.sin(collision * np.pi)
        scale = 1.25 + 0.28 * _ease_out(collision)
        text = "DOMAIN CLASH"
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 3
        size = cv2.getTextSize(text, font, scale, thickness)[0]
        origin = ((width - size[0]) // 2, int(height * 0.47))

        glow = np.zeros_like(frame)
        for offset, weight in ((10, 0.22), (5, 0.35), (0, 1.0)):
            cv2.putText(glow, text, (origin[0] - offset // 2, origin[1]), font, scale, (255, 255, 255), thickness + offset // 3, cv2.LINE_AA)
            cv2.addWeighted(glow, weight * alpha, frame, 1.0, 0, dst=frame)
            glow.fill(0)
