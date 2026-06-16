import os

import cv2
import numpy as np


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _ease_out_cubic(value):
    value = _clamp(value)
    return 1.0 - pow(1.0 - value, 3)


def _ease_in_out(value):
    value = _clamp(value)
    return value * value * (3.0 - 2.0 * value)


class PortraitRenderer:
    def __init__(self, portrait_map, glow_map=None):
        self.portrait_map = portrait_map
        self.glow_map = glow_map or {}
        self.images = {}
        self.base_cache = {}
        self._load_images()

    def _load_images(self):
        for domain, paths in self.portrait_map.items():
            if isinstance(paths, str):
                paths = [paths]

            for path in paths:
                if not os.path.exists(path):
                    continue

                image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if image is None:
                    continue

                if len(image.shape) == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
                elif image.shape[2] == 3:
                    alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
                    image = np.dstack((image, alpha))

                self.images[domain] = image
                break

    def clear_cache(self):
        self.base_cache.clear()

    def render(self, frame, domain, timeline, elapsed):
        image = self.images.get(domain)
        if image is None:
            return frame

        state = timeline["state"].value if hasattr(timeline["state"], "value") else str(timeline["state"])
        progress = timeline["progress"]
        reveal = timeline["reveal"]
        closing = timeline["closing"]
        height, width = frame.shape[:2]

        base = self._get_base_image(domain, height)
        if base is None:
            return frame

        phase = self._phase_values(state, progress, reveal, closing, elapsed)
        if phase["alpha"] <= 0.01 and phase["effect"] <= 0.01:
            return frame

        portrait = self._scale_image(base, phase["scale"])
        if phase["blur"] > 0:
            portrait = self._blur_image(portrait, phase["blur"])

        ph, pw = portrait.shape[:2]
        x = int(width * 0.045 - pw * 0.08 + phase["slide"])
        y = int(height * 0.50 - ph * 0.50 + phase["float"])

        self._draw_domain_effects(frame, domain, x, y, pw, ph, elapsed, phase["effect"])
        self._draw_glow(frame, portrait[:, :, 3], x, y, domain, phase["glow"] * phase["alpha"])
        self._alpha_blend(frame, portrait, x, y, phase["alpha"])
        return frame

    def _get_base_image(self, domain, frame_height):
        target_h = int(frame_height * 0.74)
        key = (domain, target_h)
        if key in self.base_cache:
            return self.base_cache[key]

        image = self.images.get(domain)
        if image is None:
            return None

        h, w = image.shape[:2]
        if h <= 0 or w <= 0:
            return None

        scale = target_h / h
        target_w = max(1, int(w * scale))
        base = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
        self.base_cache[key] = base
        return base

    def _phase_values(self, state, progress, reveal, closing, elapsed):
        if state == "OPENING":
            p = _ease_out_cubic(progress)
            return {
                "alpha": 0.0,
                "scale": 0.86 + 0.06 * p,
                "slide": -190 + 50 * p,
                "float": 0,
                "blur": 7,
                "glow": 0.0,
                "effect": 0.28 * p,
            }

        if state == "REVEAL":
            p = _ease_out_cubic(progress)
            return {
                "alpha": p,
                "scale": 0.90 + 0.10 * p,
                "slide": -115 * (1.0 - p),
                "float": 0,
                "blur": 2 * (1.0 - p),
                "glow": 0.48 * p,
                "effect": 0.45 * p,
            }

        if state == "CLOSING":
            p = _ease_in_out(closing)
            return {
                "alpha": 1.0 - p,
                "scale": 1.0 - 0.04 * p,
                "slide": -130 * p,
                "float": -10 * p,
                "blur": 2 * p,
                "glow": 0.42 * (1.0 - p),
                "effect": 0.34 * (1.0 - p),
            }

        breath = 0.018 * np.sin(elapsed * 2.1)
        return {
            "alpha": _clamp(reveal),
            "scale": 1.0 + breath,
            "slide": 0,
            "float": int(np.sin(elapsed * 1.25) * 8),
            "blur": 0,
            "glow": 0.34 + 0.08 * np.sin(elapsed * 2.6),
            "effect": 0.36 + 0.08 * np.sin(elapsed * 2.2),
        }

    def _draw_domain_effects(self, frame, domain, x, y, width, height, elapsed, strength):
        strength = _clamp(strength)
        if strength <= 0:
            return

        if domain == "InfiniteVoid":
            self._draw_blue_particles(frame, x, y, width, height, elapsed, strength)
            self._draw_cosmic_light(frame, x, y, width, height, strength)
        elif domain == "MalevolentShrine":
            self._draw_red_fog(frame, x, y, width, height, elapsed, strength)
            self._draw_red_flicker(frame, x, y, width, height, elapsed, strength)
        elif domain == "HollowPurple":
            self._draw_purple_particles(frame, x, y, width, height, elapsed, strength)
            self._draw_energy_ripple(frame, x, y, width, height, elapsed, strength)

    def _draw_blue_particles(self, frame, x, y, width, height, elapsed, strength):
        rng = np.random.default_rng(int(elapsed * 28) + 11)
        color = self.glow_map.get("InfiniteVoid", (255, 210, 80))
        for _ in range(16):
            px = int(x + rng.uniform(width * 0.12, width * 0.92))
            py = int(y + rng.uniform(height * 0.08, height * 0.92))
            drift = int(np.sin(elapsed * 2.0 + px * 0.01) * 10)
            radius = max(1, int(rng.uniform(1, 3) * strength))
            particle_color = tuple(int(channel * strength * rng.uniform(0.45, 0.95)) for channel in color)
            cv2.circle(frame, (px + drift, py), radius, particle_color, -1, cv2.LINE_AA)

    def _draw_cosmic_light(self, frame, x, y, width, height, strength):
        pad = 42
        x1, y1, x2, y2 = self._clipped_rect(frame, x - pad, y - pad, width + pad * 2, height + pad * 2)
        if x1 >= x2 or y1 >= y2:
            return

        overlay = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        center = (int(x + width * 0.55) - x1, int(y + height * 0.45) - y1)
        axes = (max(1, int(width * 0.52)), max(1, int(height * 0.44)))
        cv2.ellipse(overlay, center, axes, -8, 0, 360, self.glow_map.get("InfiniteVoid", (255, 210, 80)), -1, cv2.LINE_AA)
        overlay = cv2.GaussianBlur(overlay, (0, 0), 21)
        frame[y1:y2, x1:x2] = cv2.addWeighted(overlay, 0.10 * strength, frame[y1:y2, x1:x2], 1.0, 0)

    def _draw_red_fog(self, frame, x, y, width, height, elapsed, strength):
        pad = 36
        x1, y1, x2, y2 = self._clipped_rect(frame, x - pad, y - pad, width + pad * 2, height + pad * 2)
        if x1 >= x2 or y1 >= y2:
            return

        overlay = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
        color = self.glow_map.get("MalevolentShrine", (25, 35, 255))
        for index in range(5):
            cx = int(x + width * (0.20 + 0.16 * index) + np.sin(elapsed * 0.9 + index) * 18) - x1
            cy = int(y + height * (0.62 + 0.05 * np.sin(elapsed + index))) - y1
            radius = int(width * (0.18 + 0.03 * index))
            cv2.circle(overlay, (cx, cy), max(1, radius), color, -1, cv2.LINE_AA)
        overlay = cv2.GaussianBlur(overlay, (0, 0), 19)
        frame[y1:y2, x1:x2] = cv2.addWeighted(overlay, 0.13 * strength, frame[y1:y2, x1:x2], 1.0, 0)

    def _draw_red_flicker(self, frame, x, y, width, height, elapsed, strength):
        flicker = 0.5 + 0.5 * np.sin(elapsed * 18.0)
        if flicker < 0.72:
            return
        color = self.glow_map.get("MalevolentShrine", (25, 35, 255))
        x1 = max(0, x + int(width * 0.04))
        y1 = max(0, y + int(height * 0.05))
        x2 = min(frame.shape[1], x + int(width * 0.86))
        y2 = min(frame.shape[0], y + int(height * 0.92))
        if x1 >= x2 or y1 >= y2:
            return
        frame[y1:y2, x1:x2] = cv2.addWeighted(
            frame[y1:y2, x1:x2],
            1.0,
            np.full_like(frame[y1:y2, x1:x2], color),
            0.04 * strength * flicker,
            0,
        )

    def _draw_purple_particles(self, frame, x, y, width, height, elapsed, strength):
        rng = np.random.default_rng(int(elapsed * 34) + 31)
        color = self.glow_map.get("HollowPurple", (255, 70, 255))
        center_x = x + width * 0.50
        center_y = y + height * 0.48
        for index in range(18):
            angle = elapsed * 1.2 + index * 0.72
            radius = width * rng.uniform(0.18, 0.52)
            px = int(center_x + np.cos(angle) * radius)
            py = int(center_y + np.sin(angle) * radius * 1.35)
            particle_color = tuple(int(channel * strength * rng.uniform(0.42, 0.92)) for channel in color)
            cv2.circle(frame, (px, py), max(1, int(2 * strength)), particle_color, -1, cv2.LINE_AA)

    def _draw_energy_ripple(self, frame, x, y, width, height, elapsed, strength):
        color = self.glow_map.get("HollowPurple", (255, 70, 255))
        center = (int(x + width * 0.48), int(y + height * 0.50))
        for index in range(3):
            phase = (elapsed * 0.8 + index * 0.33) % 1.0
            radius = int(width * (0.22 + 0.48 * phase))
            alpha = (1.0 - phase) * strength
            ring_color = tuple(int(channel * alpha) for channel in color)
            cv2.ellipse(frame, center, (radius, max(8, int(radius * 1.35))), 4, 0, 360, ring_color, 1, cv2.LINE_AA)

    def _clipped_rect(self, frame, x, y, width, height):
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(frame_w, int(x + width))
        y2 = min(frame_h, int(y + height))
        return x1, y1, x2, y2

    def _scale_image(self, image, scale):
        if abs(scale - 1.0) < 0.01:
            return image

        h, w = image.shape[:2]
        target = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(image, target, interpolation=cv2.INTER_LINEAR)

    def _blur_image(self, image, amount):
        kernel = max(1, int(amount))
        if kernel % 2 == 0:
            kernel += 1
        if kernel <= 1:
            return image
        return cv2.GaussianBlur(image, (kernel, kernel), 0)

    def _draw_glow(self, frame, alpha_mask, x, y, domain, strength):
        strength = _clamp(strength)
        if strength <= 0:
            return

        h, w = alpha_mask.shape[:2]
        glow = np.zeros((h, w, 3), dtype=np.uint8)
        color = self.glow_map.get(domain, (255, 255, 255))
        glow[:, :] = color
        mask = cv2.GaussianBlur(alpha_mask, (0, 0), 18)
        glow_rgba = np.dstack((glow, mask))
        self._alpha_blend(frame, glow_rgba, x, y, 0.52 * strength)

    def _alpha_blend(self, frame, rgba, x, y, opacity):
        opacity = _clamp(opacity)
        if opacity <= 0:
            return

        frame_h, frame_w = frame.shape[:2]
        h, w = rgba.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + w)
        y2 = min(frame_h, y + h)
        if x1 >= x2 or y1 >= y2:
            return

        src_x1 = x1 - x
        src_y1 = y1 - y
        src_x2 = src_x1 + (x2 - x1)
        src_y2 = src_y1 + (y2 - y1)

        src = rgba[src_y1:src_y2, src_x1:src_x2]
        rgb = src[:, :, :3].astype(np.float32)
        alpha = (src[:, :, 3].astype(np.float32) / 255.0) * opacity
        alpha = alpha[:, :, None]

        roi = frame[y1:y2, x1:x2].astype(np.float32)
        blended = rgb * alpha + roi * (1.0 - alpha)
        frame[y1:y2, x1:x2] = blended.astype(np.uint8)
