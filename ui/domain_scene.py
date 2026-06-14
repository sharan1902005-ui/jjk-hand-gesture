import os
import random
from enum import Enum

import cv2
import numpy as np

from ui.effects import (
    apply_camera_shake,
    apply_fade,
    apply_rgb_glitch,
    apply_zoom,
    clamp,
    draw_energy_orb,
    draw_background_image,
    draw_glitch,
    draw_glowing_text,
    draw_hud_frame,
    draw_hollow_distortion_rings,
    draw_hollow_energy_rings,
    draw_hollow_purple_orb,
    draw_ink_splatter,
    draw_nebula_clouds,
    draw_radial_streaks,
    draw_red_fog,
    draw_scanlines,
    draw_shockwaves,
    draw_shrine_silhouette,
    draw_slash_attack,
    draw_slashes,
    draw_starfield,
    draw_status_panel,
    draw_void_core,
    draw_vortex,
    draw_webcam_hud,
    draw_purple_atmosphere,
    ease_in_out,
    ease_out_cubic,
    make_canvas,
)
from ui.particles import ParticleSystem


class DomainState(Enum):
    NORMAL = "NORMAL"
    OPENING = "OPENING"
    DOMAIN_ACTIVE = "DOMAIN_ACTIVE"
    DOMAIN_CLOSING = "DOMAIN_CLOSING"

OPENING_DURATION = 2.0
PORTRAIT_MAP = {
    "InfiniteVoid":     os.path.join("assets", "portraits", "gojo.png"),
    "MalevolentShrine": os.path.join("assets", "portraits", "sukuna.png"),
    "HollowPurple":     os.path.join("assets", "portraits", "gojo_hollow.png"),
}


DOMAIN_STYLES = {
    "InfiniteVoid": {
        "title": "INFINITE VOID",
        "color": (95, 220, 255),
        "secondary": (255, 238, 255),
        "dark": (6, 8, 18),
    },
    "MalevolentShrine": {
        "title": "MALEVOLENT SHRINE",
        "color": (20, 20, 255),
        "secondary": (90, 90, 255),
        "dark": (4, 4, 8),
    },
    "HollowPurple": {
        "title": "HOLLOW PURPLE",
        "color": (255, 0, 255),
        "secondary": (255, 120, 255),
        "dark": (10, 4, 14),
    },
}


class DomainScene:
    def __init__(self, width=1280, height=720, close_duration=0.9, audio_path=None):
        self.width = width
        self.height = height
        self.close_duration = close_duration
        self.state = DomainState.NORMAL
        self.domain = None
        self.active_started_at = 0.0
        self.closing_started_at = 0.0
        self.last_seen_at = 0.0
        self.last_time = 0.0
        self.activation_level = 0.0

        self.particles = ParticleSystem(max_particles=520)
        self.stars = self._create_stars(140)
        self.nebula_clouds = self._create_nebula_clouds(10)
        self.splatters = self._create_splatters(36)
        self.red_fog = self._create_red_fog(18)
        self.slashes = []
        self.next_slash_at = 0.0
        self.backgrounds = self._load_backgrounds()
        self.video_backgrounds = self._load_video_backgrounds()

        self.audio_paths = {
            "InfiniteVoid": audio_path or os.path.join("audio", "sfx", "infinite_void.mp3"),
            "MalevolentShrine": self._first_existing_audio(
                [
                    os.path.join("audio", "sfx", "malevolent_shrine.mp3"),
                    os.path.join("audio", "sfx", "malevolent_shrine.wav"),
                    os.path.join("audio", "sfx", "malevolent_shrine.ogg"),
                ]
            ),
            "HollowPurple": self._first_existing_audio(
                [
                    os.path.join("audio", "sfx", "hollow_purple.mp3"),
                    os.path.join("audio", "sfx", "hollow_purple.wav"),
                    os.path.join("audio", "sfx", "hollow_purple.ogg"),
                ]
            ),
        }
        self.audio_ready = False
        self.audio_playing = False
        self.current_audio_domain = None
        self.audio_warnings = set()
        self._init_audio()

    @property
    def active(self):
        return self.state != DomainState.NORMAL

    def _load_portraits(self):
        portraits = {}
        for domain, path in PORTRAIT_MAP.items():
            if not os.path.exists(path):
                continue
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is not None:
                portraits[domain] = cv2.resize(img, (350, 500), interpolation=cv2.INTER_AREA)
        return portraits

    def _draw_portrait(self, canvas, domain, progress):
        portrait = self.portraits.get(domain) if hasattr(self, "portraits") else None
        if portrait is None:
            return
        alpha = clamp(min(progress * 2, 1.0))
        h, w = portrait.shape[:2]
        y1, y2, x1, x2 = 100, 100 + h, 20, 20 + w
        if y2 > canvas.shape[0] or x2 > canvas.shape[1]:
            return
        roi = canvas[y1:y2, x1:x2]
        cv2.addWeighted(portrait, alpha, roi, 1.0 - alpha, 0, dst=roi)

    def resize(self, width, height):
        if self.width == width and self.height == height:
            return

        self.width = width
        self.height = height
        self.stars = self._create_stars(140)
        self.nebula_clouds = self._create_nebula_clouds(10)
        self.splatters = self._create_splatters(36)
        self.red_fog = self._create_red_fog(18)
        self.backgrounds = self._load_backgrounds()
        self.video_backgrounds = self._load_video_backgrounds()

    def set_gesture_visible(self, domain, visible, now):
        if visible:
            self.last_seen_at = now

            if self.state == DomainState.NORMAL:
                self.start(domain, now)
            elif self.state in (DomainState.DOMAIN_CLOSING, DomainState.OPENING) and domain == self.domain:
                self.state = DomainState.DOMAIN_ACTIVE
                self.closing_started_at = 0.0
            elif self.domain != domain:
                self.start(domain, now)
        elif self.state == DomainState.DOMAIN_ACTIVE and now - self.last_seen_at >= 0.5:
            self.close(now)

    def start(self, domain, now):
        self.state = DomainState.OPENING
        self.domain = domain
        self.active_started_at = now
        self.last_seen_at = now
        self.last_time = now
        self.closing_started_at = 0.0
        self.activation_level = 0.0
        self.particles.clear()
        self.slashes.clear()
        self.next_slash_at = now + 0.25
        self.portraits = self._load_portraits()

        style = self._style(domain)
        self.particles.burst(
            self.width / 2,
            self.height / 2,
            count=80 if domain == "InfiniteVoid" else 70 if domain == "HollowPurple" else 60,
            color=style["color"],
            speed_range=(80, 540),
            size_range=(1.8, 7.5),
            life_range=(0.8, 2.6),
            behavior="spiral" if domain in ("InfiniteVoid", "HollowPurple") else "drift",
            trail_length=6,
        )

        if domain in ("InfiniteVoid", "MalevolentShrine", "HollowPurple"):
            self._play_audio(domain)
        else:
            self._stop_audio()

    def close(self, now):
        if self.state == DomainState.DOMAIN_CLOSING:
            return

        self.state = DomainState.DOMAIN_CLOSING
        self.closing_started_at = now

    def update(self, now):
        if self.last_time <= 0:
            self.last_time = now

        dt = min(0.05, max(0.001, now - self.last_time))
        self.last_time = now

        if self.state == DomainState.OPENING and now - self.active_started_at >= OPENING_DURATION:
            self.state = DomainState.DOMAIN_ACTIVE

        target = 1.0 if self.state in (DomainState.OPENING, DomainState.DOMAIN_ACTIVE) else 0.0
        speed = 4.4 if target > self.activation_level else 2.8
        self.activation_level += (target - self.activation_level) * clamp(dt * speed)

        center = (self.width / 2, self.height / 2)
        self.particles.update(dt, center=center)
        self._update_slashes(dt)

        if self.state == DomainState.DOMAIN_CLOSING:
            self.particles.fade_all(0.93)
            if now - self.closing_started_at >= self.close_duration:
                self.state = DomainState.NORMAL
                self.domain = None
                self.activation_level = 0.0
                self.particles.clear()
                self._stop_audio()

        return dt

    def render_idle(self, webcam_frame, gesture, confidence):
        canvas = make_canvas(self.width, self.height)
        draw_hud_frame(canvas, color=(255, 110, 35), intensity=0.75)

        center = (self.width // 2, self.height // 2)
        pulse = 0.55 + 0.45 * np.sin(cv2.getTickCount() / cv2.getTickFrequency() * 2.2)
        cv2.circle(canvas, center, int(125 + pulse * 16), (20, 18, 15), 1, cv2.LINE_AA)
        cv2.circle(canvas, center, int(220 + pulse * 24), (14, 18, 24), 1, cv2.LINE_AA)
        cv2.line(canvas, (center[0] - 180, center[1]), (center[0] + 180, center[1]), (40, 80, 90), 1, cv2.LINE_AA)
        cv2.line(canvas, (center[0], center[1] - 140), (center[0], center[1] + 140), (40, 80, 90), 1, cv2.LINE_AA)

        draw_status_panel(canvas, gesture, confidence, state=DomainState.NORMAL.value, activation_level=0.0)
        draw_webcam_hud(canvas, webcam_frame)
        draw_scanlines(canvas, opacity=0.065, spacing=6)
        return canvas

    def render(self, webcam_frame, now, gesture="Waiting...", confidence=""):
        self.update(now)

        if self.state == DomainState.NORMAL:
            return self.render_idle(webcam_frame, gesture, confidence)

        if self.state == DomainState.OPENING:
            return self._render_opening(webcam_frame, now, gesture, confidence)

        style = self._style(self.domain)
        elapsed = now - self.active_started_at
        close_progress = 0.0
        if self.state == DomainState.DOMAIN_CLOSING:
            close_progress = clamp((now - self.closing_started_at) / self.close_duration)

        intensity = self._scene_intensity(elapsed, close_progress)
        canvas = make_canvas(self.width, self.height)

        self._spawn_scene_particles(style, intensity)

        if self.domain == "InfiniteVoid":
            self._render_infinite_void(canvas, style, elapsed, intensity, close_progress)
        elif self.domain == "MalevolentShrine":
            self._render_malevolent_shrine(canvas, style, elapsed, intensity, close_progress)
        elif self.domain == "HollowPurple":
            self._render_hollow_purple(canvas, style, elapsed, intensity, close_progress)
        else:
            self._render_generic(canvas, style, elapsed, intensity, close_progress)

        self.particles.draw(canvas, glow_strength=0.55 if self.domain == "InfiniteVoid" else 0.42)
        self._draw_portrait(canvas, self.domain, intensity)
        self._draw_title(canvas, style, elapsed, intensity, close_progress)

        if self.domain == "InfiniteVoid":
            zoom = 1.0 + 0.025 * intensity * ease_out_cubic(clamp(elapsed / 3.5))
            canvas = apply_zoom(canvas, zoom)

        shake = int((2 + 5 * np.sin(elapsed * 2.1) ** 2) * intensity)
        canvas = apply_camera_shake(canvas, shake)

        fade_in = 1.0 - clamp(elapsed / 0.28)
        fade_out = ease_in_out(close_progress)
        canvas = apply_fade(canvas, max(fade_in, fade_out))

        draw_status_panel(canvas, gesture, confidence, state=self.state.value, activation_level=intensity)
        draw_webcam_hud(canvas, webcam_frame)
        draw_scanlines(canvas, opacity=0.075, spacing=5)
        return canvas

    def _init_audio(self):
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._pygame = pygame
            self.audio_ready = True
        except Exception:
            self._pygame = None
            self.audio_ready = False

    def _first_existing_audio(self, paths):
        for path in paths:
            if os.path.exists(path):
                return path
        return paths[0]

    def _play_audio(self, domain):
        if not self.audio_ready:
            if "mixer" not in self.audio_warnings:
                print("Audio disabled: pygame mixer could not initialize.")
                self.audio_warnings.add("mixer")
            return

        audio_path = self.audio_paths.get(domain)
        if not audio_path or not os.path.exists(audio_path):
            if domain not in self.audio_warnings:
                print(f"Audio missing for {domain}: expected {audio_path}")
                if domain == "MalevolentShrine" and os.path.exists(os.path.join("assets", "backgrounds", "malevolent_shrine.mp4")):
                    print("Malevolent Shrine MP4 is present, but MP4 audio must be extracted to audio/sfx/malevolent_shrine.mp3, .wav, or .ogg.")
                self.audio_warnings.add(domain)
            return

        if self.audio_playing and self.current_audio_domain == domain:
            return

        try:
            self._pygame.mixer.music.load(audio_path)
            self._pygame.mixer.music.play()
            self.audio_playing = True
            self.current_audio_domain = domain
        except Exception:
            print(f"Audio failed for {domain}: could not play {audio_path}")
            self.audio_playing = False
            self.current_audio_domain = None

    def _stop_audio(self):
        if not self.audio_playing or not self.audio_ready:
            return

        try:
            self._pygame.mixer.music.fadeout(450)
        except Exception:
            pass
        self.audio_playing = False
        self.current_audio_domain = None

    def _style(self, domain):
        return DOMAIN_STYLES.get(
            domain,
            {"title": str(domain).upper(), "color": (255, 255, 255), "secondary": (180, 220, 255), "dark": (0, 0, 0)},
        )

    def _load_backgrounds(self):
        backgrounds = {}
        search_paths = {
            "InfiniteVoid": [
                os.path.join("assets", "backgrounds", "infinite_void.png"),
                os.path.join("assets", "backgrounds", "infinite_void.jpg"),
                os.path.join("assets", "backgrounds", "infinite_void.jpeg"),
            ],
            "MalevolentShrine": [
                os.path.join("assets", "backgrounds", "malevolent_shrine.png"),
                os.path.join("assets", "backgrounds", "malevolent_shrine.jpg"),
                os.path.join("assets", "backgrounds", "malevolent_shrine.jpeg"),
            ]
        }

        for domain, paths in search_paths.items():
            for path in paths:
                if not os.path.exists(path):
                    continue

                image = cv2.imread(path, cv2.IMREAD_COLOR)
                if image is None:
                    continue

                backgrounds[domain] = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
                break

        return backgrounds

    def _load_video_backgrounds(self):
        videos = {}
        path = os.path.join("assets", "backgrounds", "malevolent_shrine.mp4")
        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                videos["MalevolentShrine"] = {"cap": cap, "frame": None, "last_read": 0.0}
        return videos

    def _read_video_background(self, domain, now):
        video = self.video_backgrounds.get(domain)
        if not video or now - video["last_read"] < 1 / 20:
            return None if not video else video["frame"]

        ok, frame = video["cap"].read()
        if not ok:
            video["cap"].set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = video["cap"].read()

        if ok:
            video["frame"] = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
            video["last_read"] = now

        return video["frame"]

    def _scene_intensity(self, elapsed, close_progress):
        open_level = ease_out_cubic(clamp(elapsed / 0.8))
        close_level = 1.0 - ease_in_out(close_progress)
        return clamp(open_level * close_level * max(self.activation_level, 0.2))

    def _create_stars(self, count):
        return [
            (
                random.uniform(0, self.width),
                random.uniform(0, self.height),
                random.uniform(35, 300),
                random.uniform(1, 3.4),
                random.uniform(0, np.pi * 2),
            )
            for _ in range(count)
        ]

    def _create_nebula_clouds(self, count):
        colors = [(210, 70, 130), (255, 90, 190), (170, 45, 220), (255, 150, 80), (140, 70, 255)]
        return [
            (
                random.uniform(0, self.width),
                random.uniform(0, self.height),
                random.uniform(80, 240),
                random.choice(colors),
                random.uniform(0.08, 0.28),
                random.uniform(0, np.pi * 2),
            )
            for _ in range(count)
        ]

    def _create_splatters(self, count):
        splatters = []
        for _ in range(count):
            edge_bias = random.random()
            if edge_bias < 0.55:
                x = random.choice([random.uniform(-60, self.width * 0.18), random.uniform(self.width * 0.82, self.width + 60)])
                y = random.uniform(-40, self.height + 40)
            else:
                x = random.uniform(-40, self.width + 40)
                y = random.choice([random.uniform(-50, self.height * 0.20), random.uniform(self.height * 0.80, self.height + 50)])

            splatters.append((x, y, random.uniform(10, 58), random.choice([(255, 255, 255), (25, 28, 36), (0, 0, 0)]), random.uniform(0, np.pi * 2)))
        return splatters

    def _create_red_fog(self, count):
        colors = [(0, 0, 90), (0, 18, 140), (0, 30, 200), (10, 10, 70)]
        return [
            (
                random.uniform(0, self.width),
                random.uniform(0, self.height),
                random.uniform(100, 260),
                random.uniform(0.07, 0.22),
                random.uniform(0, np.pi * 2),
                random.choice(colors),
            )
            for _ in range(count)
        ]

    def _spawn_slash(self, intensity):
        self.slashes.append(
            {
                "x": random.uniform(self.width * 0.1, self.width * 0.9),
                "y": random.uniform(self.height * 0.16, self.height * 0.82),
                "length": random.uniform(self.width * 0.35, self.width * 0.85),
                "angle": random.choice((random.uniform(-0.9, -0.35), random.uniform(0.35, 0.9))),
                "life": random.uniform(0.16, 0.34),
                "age": 0.0,
                "intensity": intensity,
            }
        )

        if len(self.slashes) > 8:
            self.slashes.pop(0)

    def _update_slashes(self, dt):
        for slash in self.slashes:
            slash["age"] += dt
        self.slashes = [slash for slash in self.slashes if slash["age"] < slash["life"]]

    def _spawn_scene_particles(self, style, intensity):
        color = style["color"]
        if intensity <= 0.03:
            return

        if self.domain == "InfiniteVoid":
            dust_count = 2 if intensity > 0.75 else 1
            self.particles.spawn_cosmic_dust(self.width, self.height, dust_count, random.choice(((255, 120, 210), (180, 80, 255), color)), intensity=0.72 * intensity)
            if random.random() < 0.45 * intensity:
                self.particles.spawn_inward_star_streak(self.width, self.height, random.choice((style["secondary"], (255, 170, 235), (210, 115, 255))), intensity=intensity)
        elif self.domain == "MalevolentShrine":
            self.particles.spawn_embers(self.width, self.height, 7 if intensity > 0.7 else 4, intensity=intensity)
            if random.random() < 0.22 * intensity:
                self.particles.spawn_blood_sparks(self.width, self.height, random.randint(2, 5), intensity=intensity)
        elif self.domain == "HollowPurple":
            self.particles.spawn_hollow_purple_spiral(self.width, self.height, 6 if intensity > 0.72 else 4, intensity=intensity)
            if random.random() < 0.28 * intensity:
                self.particles.spawn_light_streak(self.width, self.height, style["secondary"], intensity=0.7 * intensity)
        else:
            self.particles.stream_from_edges(self.width, self.height, 3, color)

    def _render_opening(self, webcam_frame, now, gesture, confidence):
        elapsed = now - self.active_started_at
        progress = clamp(elapsed / OPENING_DURATION)
        style = self._style(self.domain)
        canvas = make_canvas(self.width, self.height)
        center = (self.width // 2, self.height // 2)

        if self.domain == "InfiniteVoid":
            self._render_infinite_void_opening(canvas, style, elapsed, progress)
            self.particles.update(1 / 60)
            self.particles.draw(canvas, glow_strength=0.48)
            draw_status_panel(canvas, gesture, confidence, state="OPENING", activation_level=progress)
            draw_webcam_hud(canvas, webcam_frame)
            draw_scanlines(canvas, opacity=0.06, spacing=6)
            return canvas

        if progress < 0.25:
            fade = clamp(elapsed / 0.25)
            cv2.rectangle(canvas, (0, 0), (self.width, self.height), (0, 0, 0), -1)
            canvas = apply_fade(canvas, 1.0 - fade)

        elif progress < 0.5:
            gather = clamp((elapsed - 0.5) / 0.5)
            self.particles.burst(self.width / 2, self.height / 2, count=12,
                color=style["color"], speed_range=(60, 200), size_range=(1, 4), life_range=(0.4, 1.0))
            draw_radial_streaks(canvas, center, elapsed, style["secondary"], intensity=gather * 0.6, count=18)

        else:
            reveal = clamp((elapsed - 1.0) / 1.0)
            draw_radial_streaks(canvas, center, elapsed, style["secondary"], intensity=0.7, count=24)
            draw_glowing_text(canvas, "DOMAIN EXPANSION", (self.width // 2, int(self.height * 0.42)),
                font_scale=1.4 + 0.2 * reveal, color=style["color"], thickness=3, glow_layers=5, alpha=reveal)

        self.particles.update(1 / 60)
        self.particles.draw(canvas)
        canvas = apply_fade(canvas, 1.0 - clamp(elapsed / 0.5))
        draw_status_panel(canvas, gesture, confidence, state="OPENING", activation_level=progress)
        draw_webcam_hud(canvas, webcam_frame)
        draw_scanlines(canvas, opacity=0.07, spacing=6)
        return canvas

    def _draw_cosmic_atmosphere(self, canvas, elapsed, intensity):
        intensity = clamp(intensity)
        if intensity <= 0:
            return

        height, width = canvas.shape[:2]
        scale = 0.32
        small_w = max(1, int(width * scale))
        small_h = max(1, int(height * scale))
        center = (small_w // 2, small_h // 2)
        max_radius = int(np.hypot(small_w, small_h) * 0.62)
        atmosphere = np.zeros((small_h, small_w, 3), dtype=np.uint8)

        for radius_scale, color, alpha in (
            (1.08, (42, 10, 30), 0.34),
            (0.82, (72, 16, 58), 0.22),
            (0.56, (80, 28, 8), 0.16),
        ):
            pulse = 0.94 + 0.06 * np.sin(elapsed * (0.7 + radius_scale))
            layer_color = tuple(int(channel * alpha) for channel in color)
            cv2.circle(atmosphere, center, int(max_radius * radius_scale * pulse), layer_color, -1, cv2.LINE_AA)

        atmosphere = cv2.GaussianBlur(atmosphere, (0, 0), 15)
        atmosphere = cv2.resize(atmosphere, (width, height), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(atmosphere, 0.9 * intensity, canvas, 1.0, 0, dst=canvas)

        edge_alpha = 0.16 * intensity
        margin_x = max(1, int(width * 0.13))
        margin_y = max(1, int(height * 0.13))
        canvas[:margin_y, :] = (canvas[:margin_y, :] * (1.0 - edge_alpha)).astype(np.uint8)
        canvas[-margin_y:, :] = (canvas[-margin_y:, :] * (1.0 - edge_alpha)).astype(np.uint8)
        canvas[:, :margin_x] = (canvas[:, :margin_x] * (1.0 - edge_alpha)).astype(np.uint8)
        canvas[:, -margin_x:] = (canvas[:, -margin_x:] * (1.0 - edge_alpha)).astype(np.uint8)

    def _draw_nebula_expansion(self, canvas, elapsed, intensity, growth=1.0):
        draw_nebula_clouds(canvas, self.nebula_clouds, elapsed * 0.62, intensity=0.78 * intensity * growth)
        scale = 0.34
        small_w = max(1, int(self.width * scale))
        small_h = max(1, int(self.height * scale))
        center_x = small_w / 2
        center_y = small_h / 2
        overlay = np.zeros((small_h, small_w, 3), dtype=np.uint8)
        for index, color in enumerate(((255, 80, 180), (190, 65, 255), (255, 150, 85), (150, 35, 190))):
            angle = elapsed * (0.18 + index * 0.035) + index * np.pi * 0.55
            radius = min(small_w, small_h) * (0.23 + 0.13 * index) * growth
            x = int(center_x + np.cos(angle) * radius)
            y = int(center_y + np.sin(angle * 0.8) * radius * 0.55)
            cv2.circle(overlay, (x, y), int(min(small_w, small_h) * (0.20 + index * 0.04) * growth), color, -1, cv2.LINE_AA)
        overlay = cv2.GaussianBlur(overlay, (0, 0), 13)
        overlay = cv2.resize(overlay, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(overlay, 0.18 * clamp(intensity), canvas, 1.0, 0, dst=canvas)

    def _draw_inward_star_streaks(self, canvas, elapsed, intensity, count=58):
        center = (self.width / 2, self.height / 2)
        max_radius = np.hypot(self.width, self.height) * 0.68
        core_limit = min(self.width, self.height) * 0.16
        rng = random.Random(9127)

        for _ in range(count):
            angle = rng.uniform(0, np.pi * 2)
            phase = (elapsed * rng.uniform(0.42, 1.05) + rng.random()) % 1.0
            distance = core_limit + (1.0 - phase) * (max_radius - core_limit)
            tail = 28 + 165 * phase * intensity
            x = center[0] + np.cos(angle) * distance
            y = center[1] + np.sin(angle) * distance
            x2 = center[0] + np.cos(angle) * min(max_radius, distance + tail)
            y2 = center[1] + np.sin(angle) * min(max_radius, distance + tail)
            alpha = clamp((0.18 + phase * 0.92) * intensity)
            color = rng.choice(((255, 240, 255), (255, 165, 230), (210, 105, 255)))
            streak_color = tuple(int(channel * alpha) for channel in color)
            cv2.line(canvas, (int(x), int(y)), (int(x2), int(y2)), streak_color, 1, cv2.LINE_AA)

    def _draw_space_distortion_rings(self, canvas, center, elapsed, intensity, close_progress=0.0):
        close_factor = 1.0 - ease_in_out(close_progress)
        if intensity <= 0 or close_factor <= 0:
            return

        max_radius = min(self.width, self.height) * 0.45
        ring = np.zeros_like(canvas)
        for index in range(3):
            phase = (elapsed * 0.38 + index * 0.22) % 1.0
            radius = int((0.32 + phase * 0.72) * max_radius * close_factor)
            alpha = (1.0 - phase) * intensity
            if alpha <= 0.04:
                continue
            axes = (radius, max(8, int(radius * (0.42 + 0.035 * np.sin(elapsed + index)))))
            color = (int(255 * alpha), int(125 * alpha), int(245 * alpha))
            cv2.ellipse(ring, center, axes, elapsed * 12 + index * 24, 0, 360, color, 1, cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (0, 0), 2)
        cv2.addWeighted(ring, 0.64, canvas, 1.0, 0, dst=canvas)

    def _draw_accretion_ring(self, canvas, center, radius, elapsed, intensity, formed=1.0):
        formed = clamp(formed)
        if formed <= 0:
            return

        ring = np.zeros_like(canvas)
        rx = max(8, int(radius * (1.72 + 0.05 * np.sin(elapsed * 1.8))))
        ry = max(6, int(radius * (0.50 + 0.03 * np.cos(elapsed * 1.2))))
        rotation = elapsed * 78

        for index, scale in enumerate((1.16, 0.98, 0.80)):
            axes = (int(rx * scale), max(4, int(ry * scale)))
            thickness = max(1, int((7 - index * 1.25) * intensity * formed))
            for arc in range(3):
                start = int(rotation * (1.0 + index * 0.12) + arc * 120 + index * 18)
                span = int(42 + 34 * np.sin(elapsed * 1.5 + arc + index))
                color = (
                    int((70 + index * 36) * intensity * formed),
                    int((188 + index * 14) * intensity * formed),
                    int(255 * intensity * formed),
                )
                cv2.ellipse(ring, center, axes, -8, start, start + span, color, thickness, cv2.LINE_AA)

        blur = cv2.GaussianBlur(ring, (0, 0), 7)
        cv2.addWeighted(blur, 0.70 * intensity * formed, canvas, 1.0, 0, dst=canvas)
        cv2.addWeighted(ring, 0.95 * formed, canvas, 1.0, 0, dst=canvas)

    def _draw_black_hole(self, canvas, center, radius, elapsed, intensity):
        radius = max(4, int(radius))
        halo = np.zeros_like(canvas)
        for scale, color, alpha in (
            (2.35, (95, 40, 125), 0.16),
            (1.72, (160, 70, 205), 0.18),
            (1.18, (245, 230, 255), 0.34),
        ):
            halo_color = tuple(int(channel * alpha) for channel in color)
            cv2.circle(halo, center, int(radius * scale), halo_color, -1 if scale > 1.7 else 3, cv2.LINE_AA)
        halo = cv2.GaussianBlur(halo, (0, 0), 9)
        cv2.addWeighted(halo, intensity, canvas, 1.0, 0, dst=canvas)

        cv2.circle(canvas, center, int(radius * 1.08), (1, 1, 4), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius, (0, 0, 0), -1, cv2.LINE_AA)
        rim_color = (int(185 * intensity), int(205 * intensity), int(255 * intensity))
        cv2.circle(canvas, center, int(radius * (1.03 + 0.02 * np.sin(elapsed * 2.4))), rim_color, 1, cv2.LINE_AA)

    def _render_infinite_void_opening(self, canvas, style, elapsed, progress):
        center = (self.width // 2, self.height // 2)
        stage1 = ease_out_cubic(clamp(elapsed / 0.36))
        stage2 = ease_out_cubic(clamp((elapsed - 0.34) / 0.42))
        stage3 = ease_out_cubic(clamp((elapsed - 0.72) / 0.48))
        stage4 = ease_out_cubic(clamp((elapsed - 1.08) / 0.45))
        stage5 = ease_out_cubic(clamp((elapsed - 1.42) / 0.46))
        radius = min(self.width, self.height) * (0.035 + 0.15 * stage1 + 0.035 * stage2)

        self._draw_cosmic_atmosphere(canvas, elapsed, 0.85 * progress)
        self._draw_nebula_expansion(canvas, elapsed, stage3, growth=0.28 + 0.72 * stage3)
        draw_starfield(canvas, self.stars, elapsed, color=(255, 230, 250), intensity=0.25 + 0.45 * progress, pull=0.8 * progress)
        self._draw_space_distortion_rings(canvas, center, elapsed, 0.72 * stage4)
        self._draw_inward_star_streaks(canvas, elapsed * (1.0 + 1.8 * stage4), 0.85 * stage4, count=30)
        self._draw_accretion_ring(canvas, center, radius, elapsed * (0.7 + 1.8 * stage2), 0.95 * progress, formed=stage2)
        self._draw_black_hole(canvas, center, radius, elapsed, 1.0)

        if stage5 > 0:
            draw_glowing_text(canvas, "DOMAIN EXPANSION", (self.width // 2, int(self.height * 0.37)),
                font_scale=1.35 + 0.16 * stage5, color=style["color"], thickness=3, glow_layers=5, alpha=stage5)
            draw_glowing_text(canvas, "INFINITE VOID", (self.width // 2, int(self.height * 0.50)),
                font_scale=1.05 + 0.12 * stage5, color=style["secondary"], thickness=2, glow_layers=4, alpha=stage5)

    def _render_infinite_void(self, canvas, style, elapsed, intensity, close_progress):
        center = (self.width // 2, self.height // 2)
        collapse = ease_in_out(close_progress)
        draw_background_image(canvas, self.backgrounds.get("InfiniteVoid"), alpha=0.22 * intensity)
        active = ease_out_cubic(clamp(elapsed / 1.3))
        black_hole_radius = min(self.width, self.height) * (0.20 + 0.018 * np.sin(elapsed * 1.2))
        black_hole_radius *= (1.0 - 0.72 * collapse)

        self._draw_cosmic_atmosphere(canvas, elapsed, intensity)
        self._draw_nebula_expansion(canvas, elapsed, intensity, growth=0.9 + 0.12 * np.sin(elapsed * 0.35))
        draw_starfield(canvas, self.stars, elapsed * 0.55, color=style["secondary"], intensity=0.56 * intensity, pull=1.4 * intensity)
        self._draw_inward_star_streaks(canvas, elapsed * (1.3 + intensity), 0.82 * intensity, count=36)
        self._draw_space_distortion_rings(canvas, center, elapsed, 0.86 * intensity, close_progress)
        self._draw_accretion_ring(canvas, center, black_hole_radius, elapsed * 1.15, intensity, formed=active)
        self._draw_black_hole(canvas, center, black_hole_radius, elapsed, intensity)

        lens = np.zeros_like(canvas)
        cv2.ellipse(lens, center, (int(black_hole_radius * 2.25), int(black_hole_radius * 0.64)), -8, 200, 340, (255, 245, 255), 2, cv2.LINE_AA)
        lens = cv2.GaussianBlur(lens, (0, 0), 7)
        cv2.addWeighted(lens, 0.45 * intensity * (1.0 - collapse), canvas, 1.0, 0, dst=canvas)

    def _render_malevolent_shrine(self, canvas, style, elapsed, intensity, close_progress):
        now = self.active_started_at + elapsed
        close = ease_in_out(close_progress)
        shrine_alpha = ease_out_cubic(clamp((elapsed - 0.25) / 0.75)) * (1.0 - close)
        video_frame = self._read_video_background("MalevolentShrine", now)

        draw_background_image(canvas, self.backgrounds.get("MalevolentShrine"), alpha=0.18 * intensity)
        draw_background_image(canvas, video_frame, alpha=0.12 * intensity)
        draw_red_fog(canvas, self.red_fog, elapsed, intensity=0.95 * intensity)

        red_wash = np.zeros_like(canvas)
        red_wash[:, :] = (0, 0, int(95 * intensity))
        cv2.addWeighted(red_wash, 0.16 * intensity, canvas, 1.0, 0, dst=canvas)

        horizon = int(self.height * 0.72)
        cv2.rectangle(canvas, (0, horizon), (self.width, self.height), (0, 0, int(28 * intensity)), -1)
        draw_shrine_silhouette(
            canvas,
            center=(self.width // 2, int(self.height * 0.49)),
            scale=0.82 + 0.08 * intensity,
            intensity=0.9 * shrine_alpha,
            pulse=np.sin(elapsed * 4.0),
        )

        if self.state == DomainState.DOMAIN_ACTIVE and now >= self.next_slash_at:
            if random.random() < 0.82 * intensity:
                self._spawn_slash(intensity)
            self.next_slash_at = now + random.uniform(0.16, 0.46)

        for slash in self.slashes:
            draw_slash_attack(canvas, slash, intensity=slash["intensity"] * (1.0 - close))

        if random.random() < 0.16 * intensity and close_progress <= 0:
            apply_rgb_glitch(canvas, intensity=random.uniform(0.18, 0.42) * intensity)

        if random.random() < 0.10 * intensity:
            draw_glitch(canvas, intensity=0.18 * intensity)

    def _render_hollow_purple(self, canvas, style, elapsed, intensity, close_progress):
        center = (self.width // 2, self.height // 2)
        close = ease_in_out(close_progress)

        # Growing orb: starts small, expands to 250px max
        orb_radius = min(40 + int(elapsed * 60), 250)
        orb_radius = max(6, int(orb_radius * (1.0 - 0.82 * close)))

        open_growth = ease_out_cubic(clamp(elapsed / 2.4))
        unstable_pulse = 0.86 + 0.14 * np.sin(elapsed * 4.8)
        base_radius = min(self.width, self.height) * (0.045 + 0.185 * open_growth)

        draw_purple_atmosphere(canvas, elapsed, intensity=0.85 * intensity)
        draw_radial_streaks(canvas, center, elapsed * 0.9, style["secondary"], intensity=0.28 * intensity, count=16)
        draw_hollow_distortion_rings(canvas, center, elapsed, intensity=0.85 * intensity, close_progress=close_progress)
        draw_shockwaves(canvas, center, elapsed, style["color"], intensity=0.42 * intensity, interval=0.86)
        draw_hollow_energy_rings(canvas, center, int(orb_radius * 1.32), elapsed, intensity=intensity)
        draw_vortex(canvas, center, int(orb_radius * 3.25), style["secondary"], rotation=-elapsed * 1.35, rings=7, intensity=0.55 * intensity)
        draw_hollow_purple_orb(canvas, center, orb_radius, elapsed, intensity=intensity)

        # Expanding shockwave ring every second
        shockwave_radius = int((elapsed % 1.0) * 300)
        sw_alpha = 1.0 - (elapsed % 1.0)
        sw_color = tuple(int(c * sw_alpha * intensity) for c in style["color"])
        cv2.circle(canvas, center, max(1, shockwave_radius), sw_color, 3, cv2.LINE_AA)

        if self.state == DomainState.DOMAIN_CLOSING:
            collapse_flash = np.zeros_like(canvas)
            cv2.circle(collapse_flash, center, int(orb_radius * (1.6 + close * 2.4)), style["secondary"], 1, cv2.LINE_AA)
            cv2.addWeighted(collapse_flash, 0.55 * (1.0 - close), canvas, 1.0, 0, dst=canvas)

    def _render_generic(self, canvas, style, elapsed, intensity, close_progress):
        center = (self.width // 2, self.height // 2)
        draw_vortex(canvas, center, int(260 * intensity * (1.0 - 0.65 * close_progress)), style["color"], rotation=elapsed, rings=6, intensity=intensity)

    def _draw_title(self, canvas, style, elapsed, intensity, close_progress):
        reveal = ease_out_cubic(clamp((elapsed - 0.35) / 0.7))
        alpha = reveal * (1.0 - ease_in_out(close_progress))
        if alpha <= 0:
            return

        flicker = 1.0
        if self.domain == "MalevolentShrine":
            flicker = 0.78 + 0.22 * (random.random() if random.random() < 0.35 else 1.0)

        pulse = (1.0 + 0.035 * np.sin(elapsed * 3.2)) * flicker
        scale_push = 0.16 * (1.0 - reveal)
        center_x = self.width // 2
        center_y = int(self.height * 0.42)
        y_offset = int((1.0 - reveal) * 44)

        draw_glowing_text(
            canvas,
            "DOMAIN EXPANSION",
            (center_x, center_y - 56 + y_offset),
            font_scale=(1.55 + scale_push) * pulse,
            color=style["color"],
            thickness=3,
            glow_layers=5,
            alpha=alpha,
        )
        draw_glowing_text(
            canvas,
            style["title"],
            (center_x, center_y + 42 + y_offset),
            font_scale=(1.16 + scale_push * 0.7) * pulse,
            color=style["secondary"],
            thickness=2,
            glow_layers=4,
            alpha=alpha,
        )
