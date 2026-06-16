import os
import random

import cv2
import numpy as np

from ui.animation import scale_fade
from ui.effects import (
    apply_camera_shake,
    apply_fade,
    apply_rgb_glitch,
    apply_zoom,
    clamp,
    draw_background_image,
    draw_glitch,
    draw_glowing_text,
    draw_hud_frame,
    draw_hollow_distortion_rings,
    draw_hollow_energy_rings,
    draw_hollow_purple_orb,
    draw_radial_streaks,
    draw_red_fog,
    draw_scanlines,
    draw_shockwaves,
    draw_shrine_silhouette,
    draw_slash_attack,
    draw_status_panel,
    draw_vortex,
    draw_webcam_hud,
    draw_purple_atmosphere,
    ease_in_out,
    ease_out_cubic,
    make_canvas,
)
from ui.domain_clash import CLASH_DURATION, DomainClashController, DomainClashRenderer
from ui.particles import ParticleSystem
from ui.portrait_renderer import PortraitRenderer
from ui.timeline import (
    CLOSING_DURATION,
    OPENING_DURATION,
    REVEAL_DURATION,
    DomainState,
    TimelineController,
)
PORTRAIT_MAP = {
    "InfiniteVoid": os.path.join("assets", "portraits", "gojo.png"),
    "MalevolentShrine": os.path.join("assets", "portraits", "sukuna.png"),
    "HollowPurple": [
        os.path.join("assets", "portraits", "gojo.png"),
        os.path.join("assets", "portraits", "gojo_hollow.png"),
    ],
}

PORTRAIT_GLOWS = {
    "InfiniteVoid": (255, 210, 80),
    "MalevolentShrine": (25, 35, 255),
    "HollowPurple": (255, 70, 255),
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
    def __init__(self, width=1280, height=720, close_duration=CLOSING_DURATION, audio_path=None):
        self.width = width
        self.height = height
        self.close_duration = close_duration
        self.timeline_controller = TimelineController(
            opening_duration=OPENING_DURATION,
            reveal_duration=REVEAL_DURATION,
            closing_duration=close_duration,
            clash_duration=CLASH_DURATION,
        )
        self.state = DomainState.NORMAL
        self.domain = None
        self.domain_started_at = 0.0
        self.state_start_time = 0.0
        self.elapsed_time = 0.0
        self.transition_progress = 0.0
        self.active_started_at = 0.0
        self.closing_started_at = 0.0
        self.last_seen_at = 0.0
        self.last_time = 0.0
        self.activation_level = 0.0
        self.reveal_action_done = False
        self.pending_domain = None

        self.particles = ParticleSystem(max_particles=520)
        self.stars = self._create_stars(140)
        self.nebula_clouds = self._create_nebula_clouds(10)
        self.splatters = self._create_splatters(36)
        self.red_fog = self._create_red_fog(18)
        self.slashes = []
        self.next_slash_at = 0.0
        self.backgrounds = self._load_backgrounds()
        self.video_backgrounds = self._load_video_backgrounds()
        self.portrait_renderer = PortraitRenderer(PORTRAIT_MAP, PORTRAIT_GLOWS)
        self.clash_controller = DomainClashController(duration=CLASH_DURATION)
        self.clash_renderer = DomainClashRenderer()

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
        self.portrait_renderer.clear_cache()

    def set_gesture_visible(self, domain, visible, now):
        if visible:
            self.last_seen_at = now

            if self.state == DomainState.NORMAL:
                self.start(domain, now)
            elif self.state == DomainState.CLASH:
                if domain != self.domain and domain != self.pending_domain:
                    self._start_clash(self.domain, domain, now)
            elif self.state == DomainState.CLOSING and domain == self.domain:
                self._enter_state(DomainState.ACTIVE, now)
                self.closing_started_at = 0.0
            elif self.domain != domain:
                if self.state in (DomainState.REVEAL, DomainState.ACTIVE):
                    self._start_clash(self.domain, domain, now)
                else:
                    self.start(domain, now)
        elif self.state == DomainState.ACTIVE and now - self.last_seen_at >= 0.5:
            self.close(now)

    def start(self, domain, now):
        self._enter_state(DomainState.OPENING, now)
        self.domain = domain
        self.domain_started_at = now
        self.active_started_at = now
        self.last_seen_at = now
        self.last_time = now
        self.closing_started_at = 0.0
        self.activation_level = 0.0
        self.elapsed_time = 0.0
        self.transition_progress = 0.0
        self.reveal_action_done = False
        self.pending_domain = None
        self.clash_controller.clear()
        self.particles.clear()
        self.slashes.clear()
        self.next_slash_at = now + OPENING_DURATION + REVEAL_DURATION

        style = self._style(domain)
        self.particles.burst(
            self.width / 2,
            self.height / 2,
            count=28 if domain == "InfiniteVoid" else 34 if domain == "HollowPurple" else 26,
            color=style["color"],
            speed_range=(30, 170),
            size_range=(1.2, 4.2),
            life_range=(0.9, 1.8),
            behavior="spiral" if domain in ("InfiniteVoid", "HollowPurple") else "drift",
            trail_length=5,
        )

        if domain in ("InfiniteVoid", "MalevolentShrine", "HollowPurple"):
            self._play_audio(domain)
        else:
            self._stop_audio()

    def close(self, now):
        if self.state == DomainState.CLOSING:
            return

        if self.state == DomainState.CLASH:
            self.pending_domain = None
            self.clash_controller.clear()

        self._enter_state(DomainState.CLOSING, now)
        self.closing_started_at = now

    def _start_clash(self, from_domain, to_domain, now):
        if not from_domain or not to_domain or from_domain == to_domain:
            return

        self.pending_domain = to_domain
        self.clash_controller.start(from_domain, to_domain, now)
        self._enter_state(DomainState.CLASH, now)
        self.particles.clear()
        self.slashes.clear()
        if to_domain in ("InfiniteVoid", "MalevolentShrine", "HollowPurple"):
            self._play_audio(to_domain)

    def _enter_state(self, state, now):
        self.timeline_controller.enter(state, now)
        self.state = self.timeline_controller.state
        self.state_start_time = self.timeline_controller.state_start_time
        self.elapsed_time = self.timeline_controller.elapsed_time
        self.transition_progress = self.timeline_controller.transition_progress

        if state == DomainState.REVEAL:
            self.reveal_action_done = False
        elif state == DomainState.ACTIVE:
            self.active_started_at = now
            self.next_slash_at = now + 0.15

    def _state_duration(self, state=None):
        return self.timeline_controller.duration_for(state or self.state)

    def _timeline(self, now):
        return self.timeline_controller.snapshot(now, self.domain_started_at)

    def update(self, now):
        if self.last_time <= 0:
            self.last_time = now

        dt = min(0.05, max(0.001, now - self.last_time))
        self.last_time = now
        self.timeline_controller.update(now)
        self.state = self.timeline_controller.state
        self.state_start_time = self.timeline_controller.state_start_time
        self.elapsed_time = self.timeline_controller.elapsed_time
        self.transition_progress = self.timeline_controller.transition_progress

        if self.state == DomainState.OPENING and self.elapsed_time >= OPENING_DURATION:
            self._enter_state(DomainState.REVEAL, now)
        elif self.state == DomainState.REVEAL and self.elapsed_time >= REVEAL_DURATION:
            self._enter_state(DomainState.ACTIVE, now)
        elif self.state == DomainState.CLASH and self.clash_controller.finished(now):
            self._finish_clash(now)

        target = 1.0 if self.state in (DomainState.OPENING, DomainState.REVEAL, DomainState.ACTIVE, DomainState.CLASH) else 0.0
        speed = 4.4 if target > self.activation_level else 2.8
        self.activation_level += (target - self.activation_level) * clamp(dt * speed)

        center = (self.width / 2, self.height / 2)
        self.particles.update(dt, center=center)
        self._update_slashes(dt)

        if self.state == DomainState.CLOSING:
            self.particles.fade_all(0.93)
            if now - self.closing_started_at >= self.close_duration:
                self.state = DomainState.NORMAL
                self.timeline_controller.reset()
                self.domain = None
                self.pending_domain = None
                self.clash_controller.clear()
                self.domain_started_at = 0.0
                self.state_start_time = self.timeline_controller.state_start_time
                self.elapsed_time = self.timeline_controller.elapsed_time
                self.transition_progress = self.timeline_controller.transition_progress
                self.activation_level = 0.0
                self.particles.clear()
                self._stop_audio()

        return dt

    def _finish_clash(self, now):
        winner = self.pending_domain or self.clash_controller.to_domain
        if not winner:
            self.clash_controller.clear()
            self._enter_state(DomainState.NORMAL, now)
            return

        self.domain = winner
        self.pending_domain = None
        self.domain_started_at = now - OPENING_DURATION - REVEAL_DURATION
        self.active_started_at = now
        self.closing_started_at = 0.0
        self.reveal_action_done = False
        self.clash_controller.clear()
        self.particles.clear()
        self.slashes.clear()
        self._enter_state(DomainState.ACTIVE, now)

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

        if self.state == DomainState.CLASH:
            return self._render_clash(webcam_frame, now, gesture, confidence)

        style = self._style(self.domain)
        timeline = self._timeline(now)
        elapsed = timeline["domain_elapsed"]
        close_progress = timeline["closing"]

        intensity = self._scene_intensity(elapsed, close_progress)
        canvas = make_canvas(self.width, self.height)

        self._spawn_scene_particles(style, intensity, timeline)

        if self.domain == "InfiniteVoid":
            self._render_infinite_void(canvas, style, elapsed, intensity, close_progress, timeline)
        elif self.domain == "MalevolentShrine":
            self._render_malevolent_shrine(canvas, style, elapsed, intensity, close_progress, timeline)
        elif self.domain == "HollowPurple":
            self._render_hollow_purple(canvas, style, elapsed, intensity, close_progress, timeline)
        else:
            self._render_generic(canvas, style, elapsed, intensity, close_progress)

        self.particles.draw(canvas, glow_strength=0.55 if self.domain == "InfiniteVoid" else 0.42)

        if self.domain == "InfiniteVoid":
            zoom = 1.0 + 0.025 * intensity * ease_out_cubic(clamp(elapsed / 3.5))
            canvas = apply_zoom(canvas, zoom)
        elif self.domain == "HollowPurple":
            zoom = 1.0 + 0.018 * intensity * (0.5 + 0.5 * np.sin(elapsed * 4.2))
            canvas = apply_zoom(canvas, zoom)

        if self.domain == "MalevolentShrine":
            shake = int((1 + 4 * np.sin(elapsed * 3.4) ** 2) * intensity)
        else:
            shake = int((1 + 2 * np.sin(elapsed * 2.1) ** 2) * intensity)
        canvas = apply_camera_shake(canvas, shake)

        fade_in = 1.0 - clamp(elapsed / 0.28)
        fade_out = ease_in_out(close_progress)
        canvas = apply_fade(canvas, max(fade_in, fade_out))

        self.portrait_renderer.render(canvas, self.domain, timeline, elapsed)
        self._draw_title(canvas, style, timeline, intensity, close_progress)
        draw_status_panel(canvas, gesture, confidence, state=self.state.value, activation_level=intensity)
        draw_webcam_hud(canvas, webcam_frame)
        draw_scanlines(canvas, opacity=0.075, spacing=5)
        return canvas

    def _render_clash(self, webcam_frame, now, gesture, confidence):
        canvas = make_canvas(self.width, self.height)
        timeline = self.clash_controller.timeline(now)
        from_domain = self.clash_controller.from_domain or self.domain
        to_domain = self.clash_controller.to_domain or self.pending_domain or self.domain

        shake = self.clash_renderer.render(
            canvas,
            from_domain,
            to_domain,
            timeline,
            particle_system=self.particles,
        )
        self.particles.draw(canvas, glow_strength=0.62)
        canvas = apply_camera_shake(canvas, shake)

        draw_status_panel(canvas, gesture, confidence, state=DomainState.CLASH.value, activation_level=timeline["progress"])
        draw_webcam_hud(canvas, webcam_frame)
        draw_scanlines(canvas, opacity=0.08, spacing=5)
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

    def _spawn_scene_particles(self, style, intensity, timeline=None):
        color = style["color"]
        if intensity <= 0.03:
            return

        state = timeline["state"] if timeline else self.state
        progress = timeline["progress"] if timeline else self.transition_progress
        if state == DomainState.CLOSING:
            return

        if self.domain == "InfiniteVoid":
            return
        elif self.domain == "MalevolentShrine":
            ember_count = 3 if state == DomainState.OPENING else 5 if state == DomainState.REVEAL else 7 if intensity > 0.7 else 4
            self.particles.spawn_embers(self.width, self.height, ember_count, intensity=intensity)
            if state == DomainState.ACTIVE and random.random() < 0.22 * intensity:
                self.particles.spawn_blood_sparks(self.width, self.height, random.randint(2, 5), intensity=intensity)
        elif self.domain == "HollowPurple":
            spiral_count = 3 if state == DomainState.OPENING else 5 if state == DomainState.REVEAL else 6 if intensity > 0.72 else 4
            self.particles.spawn_hollow_purple_spiral(self.width, self.height, spiral_count, intensity=intensity)
            if state in (DomainState.REVEAL, DomainState.ACTIVE) and random.random() < 0.28 * intensity:
                self.particles.spawn_inward_star_streak(self.width, self.height, random.choice((style["secondary"], (255, 170, 235), (210, 115, 255))), intensity=intensity)
        else:
            self.particles.stream_from_edges(self.width, self.height, 3, color)

    def _draw_void_atmosphere(self, canvas, elapsed, intensity):
        intensity = clamp(intensity)
        if intensity <= 0:
            return

        height, width = canvas.shape[:2]
        scale = 0.28
        small_w = max(1, int(width * scale))
        small_h = max(1, int(height * scale))
        center = (small_w // 2, small_h // 2)
        max_radius = int(np.hypot(small_w, small_h) * 0.70)
        atmosphere = np.zeros((small_h, small_w, 3), dtype=np.uint8)

        for radius_scale, color, alpha in (
            (1.08, (26, 8, 34), 0.44),
            (0.82, (58, 20, 72), 0.30),
            (0.54, (70, 42, 22), 0.18),
        ):
            pulse = 0.94 + 0.06 * np.sin(elapsed * (0.7 + radius_scale))
            layer_color = tuple(int(channel * alpha) for channel in color)
            cv2.circle(atmosphere, center, int(max_radius * radius_scale * pulse), layer_color, -1, cv2.LINE_AA)

        atmosphere = cv2.GaussianBlur(atmosphere, (0, 0), 17)
        atmosphere = cv2.resize(atmosphere, (width, height), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(atmosphere, 0.9 * intensity, canvas, 1.0, 0, dst=canvas)

        edge_alpha = 0.16 * intensity
        margin_x = max(1, int(width * 0.13))
        margin_y = max(1, int(height * 0.13))
        canvas[:margin_y, :] = (canvas[:margin_y, :] * (1.0 - edge_alpha)).astype(np.uint8)
        canvas[-margin_y:, :] = (canvas[-margin_y:, :] * (1.0 - edge_alpha)).astype(np.uint8)
        canvas[:, :margin_x] = (canvas[:, :margin_x] * (1.0 - edge_alpha)).astype(np.uint8)
        canvas[:, -margin_x:] = (canvas[:, -margin_x:] * (1.0 - edge_alpha)).astype(np.uint8)

    def _draw_void_nebula(self, canvas, elapsed, intensity, growth=1.0):
        intensity = clamp(intensity)
        if intensity <= 0:
            return

        scale = 0.30
        small_w = max(1, int(self.width * scale))
        small_h = max(1, int(self.height * scale))
        center_x = small_w / 2
        center_y = small_h / 2
        overlay = np.zeros((small_h, small_w, 3), dtype=np.uint8)
        colors = ((230, 70, 120), (255, 95, 170), (180, 55, 230), (255, 130, 70), (150, 90, 255))

        for index, color in enumerate(colors):
            angle = elapsed * (0.055 + index * 0.018) + index * np.pi * 0.74
            radius = min(small_w, small_h) * (0.24 + 0.08 * index) * growth
            x = int(center_x + np.cos(angle) * radius * 1.5)
            y = int(center_y + np.sin(angle * 0.82) * radius * 0.78)
            cloud_radius = int(min(small_w, small_h) * (0.23 + index * 0.035) * growth)
            cv2.circle(overlay, (x, y), max(1, cloud_radius), color, -1, cv2.LINE_AA)

        overlay = cv2.GaussianBlur(overlay, (0, 0), 17)
        overlay = cv2.resize(overlay, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(overlay, 0.25 * intensity, canvas, 1.0, 0, dst=canvas)

    def _draw_void_warp_streaks(self, canvas, elapsed, intensity, count=64):
        intensity = clamp(intensity)
        if intensity <= 0:
            return

        center = (self.width / 2, self.height / 2)
        max_radius = np.hypot(self.width, self.height) * 0.72
        core_limit = min(self.width, self.height) * 0.19
        rng = random.Random(9127)

        for index in range(count):
            angle = rng.uniform(0, np.pi * 2)
            speed = rng.uniform(0.72, 1.9)
            phase = (elapsed * speed + rng.random()) % 1.0
            distance = core_limit + (1.0 - phase) * (max_radius - core_limit)
            tail = (80 + 310 * phase) * intensity
            curve = 0.035 * np.sin(elapsed * 1.4 + index)
            a1 = angle + curve
            a2 = angle - curve * 0.5
            x = center[0] + np.cos(a1) * distance
            y = center[1] + np.sin(a1) * distance
            x2 = center[0] + np.cos(a2) * min(max_radius, distance + tail)
            y2 = center[1] + np.sin(a2) * min(max_radius, distance + tail)
            alpha = clamp((0.08 + phase * 1.05) * intensity)
            color = rng.choice(((255, 248, 255), (255, 215, 235), (210, 170, 255), (255, 245, 210)))
            streak_color = tuple(int(channel * alpha) for channel in color)
            thickness = 1 if phase < 0.72 else 2
            cv2.line(canvas, (int(x), int(y)), (int(x2), int(y2)), streak_color, thickness, cv2.LINE_AA)

    def _draw_void_distortion(self, canvas, center, elapsed, intensity, close_progress=0.0):
        close_factor = 1.0 - ease_in_out(close_progress)
        if intensity <= 0 or close_factor <= 0:
            return

        max_radius = min(self.width, self.height) * 0.54
        ring = np.zeros_like(canvas)
        for index in range(5):
            phase = (elapsed * 0.48 + index * 0.19) % 1.0
            radius = int((0.18 + phase * 0.82) * max_radius * close_factor)
            alpha = (1.0 - phase) * intensity
            if alpha <= 0.04:
                continue
            axes = (radius, max(8, int(radius * (0.48 + 0.04 * np.sin(elapsed + index)))))
            color = (int(255 * alpha), int(155 * alpha), int(235 * alpha))
            cv2.ellipse(ring, center, axes, elapsed * 8 + index * 18, 0, 360, color, 1, cv2.LINE_AA)
        ring = cv2.GaussianBlur(ring, (0, 0), 3)
        cv2.addWeighted(ring, 0.72, canvas, 1.0, 0, dst=canvas)

    def _draw_void_accretion_ring(self, canvas, center, radius, elapsed, intensity, formed=1.0):
        formed = clamp(formed)
        if formed <= 0:
            return

        ring = np.zeros_like(canvas)
        rx = max(8, int(radius * (1.92 + 0.05 * np.sin(elapsed * 1.8))))
        ry = max(6, int(radius * (0.42 + 0.025 * np.cos(elapsed * 1.2))))

        for index, scale in enumerate((1.22, 1.03, 0.86, 0.70)):
            axes = (int(rx * scale), max(4, int(ry * scale)))
            thickness = max(1, int((8 - index * 1.25) * intensity * formed))
            rotation = elapsed * (95 + index * 32) * (1 if index % 2 == 0 else -1)
            for arc in range(3):
                start = int(rotation + arc * 122 + index * 17)
                span = int(54 + 36 * np.sin(elapsed * 1.6 + arc + index))
                color = (
                    int((105 + index * 24) * intensity * formed),
                    int((212 + index * 8) * intensity * formed),
                    int(255 * intensity * formed),
                )
                cv2.ellipse(ring, center, axes, -7, start, start + span, color, thickness, cv2.LINE_AA)

        blur = cv2.GaussianBlur(ring, (0, 0), 9)
        cv2.addWeighted(blur, 0.85 * intensity * formed, canvas, 1.0, 0, dst=canvas)
        cv2.addWeighted(ring, 0.95 * formed, canvas, 1.0, 0, dst=canvas)

    def _draw_void_singularity(self, canvas, center, radius, elapsed, intensity):
        radius = max(4, int(radius))
        pulse = 1.0 + 0.025 * np.sin(elapsed * 2.2)
        radius = max(4, int(radius * pulse))
        halo = np.zeros_like(canvas)
        for scale, color, alpha in (
            (2.80, (60, 25, 80), 0.13),
            (2.08, (120, 70, 150), 0.16),
            (1.34, (245, 236, 255), 0.30),
        ):
            halo_color = tuple(int(channel * alpha) for channel in color)
            cv2.circle(halo, center, int(radius * scale), halo_color, -1 if scale > 1.7 else 3, cv2.LINE_AA)
        halo = cv2.GaussianBlur(halo, (0, 0), 11)
        cv2.addWeighted(halo, intensity, canvas, 1.0, 0, dst=canvas)

        cv2.circle(canvas, center, int(radius * 1.10), (2, 2, 5), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius, (0, 0, 0), -1, cv2.LINE_AA)
        rim_color = (int(210 * intensity), int(232 * intensity), int(255 * intensity))
        cv2.circle(canvas, center, int(radius * 1.02), rim_color, 1, cv2.LINE_AA)

    def _render_infinite_void(self, canvas, style, elapsed, intensity, close_progress, timeline):
        center = (self.width // 2, self.height // 2)
        collapse = ease_in_out(close_progress)
        state = timeline["state"]
        progress = timeline["progress"]
        reveal = timeline["reveal"]
        active = ease_out_cubic(clamp((elapsed - OPENING_DURATION - REVEAL_DURATION) / 1.3))

        draw_background_image(canvas, self.backgrounds.get("InfiniteVoid"), alpha=0.08 * intensity * (1.0 - collapse))

        if state == DomainState.OPENING:
            singularity = ease_out_cubic(progress)
            self._draw_void_atmosphere(canvas, elapsed, 0.24 * intensity)
            self._draw_void_nebula(canvas, elapsed, 0.16 * intensity, growth=0.55)
            self._draw_void_warp_streaks(canvas, elapsed * 0.45, 0.22 * singularity * intensity, count=22)
            self._draw_void_singularity(canvas, center, min(self.width, self.height) * (0.018 + 0.052 * singularity), elapsed, 0.9 * intensity)
            return

        growth = reveal if state == DomainState.REVEAL else 1.0
        collapse_scale = 1.0 - 0.82 * collapse
        black_hole_radius = min(self.width, self.height) * (0.065 + 0.17 * growth)
        black_hole_radius *= collapse_scale

        atmosphere_level = intensity * (0.48 + 0.52 * growth) * (1.0 - collapse)
        nebula_level = intensity * growth * (1.0 - collapse)
        streak_level = intensity * (0.42 + 0.58 * active) * growth * (1.0 - collapse)
        ring_level = intensity * growth * (1.0 - collapse)

        self._draw_void_atmosphere(canvas, elapsed, atmosphere_level)
        self._draw_void_nebula(canvas, elapsed, nebula_level, growth=0.72 + 0.28 * growth)
        self._draw_void_warp_streaks(canvas, elapsed * (0.95 + 0.8 * active), streak_level, count=42 if state == DomainState.REVEAL else 64)
        self._draw_void_distortion(canvas, center, elapsed, ring_level, close_progress)
        self._draw_void_accretion_ring(canvas, center, black_hole_radius, elapsed, ring_level, formed=growth * collapse_scale)
        self._draw_void_singularity(canvas, center, black_hole_radius, elapsed, intensity * (1.0 - collapse))

        if close_progress > 0:
            fade = np.zeros_like(canvas)
            cv2.circle(fade, center, int(black_hole_radius * (1.8 + collapse * 1.8)), (0, 0, 0), -1, cv2.LINE_AA)
            fade = cv2.GaussianBlur(fade, (0, 0), 19)
            cv2.addWeighted(fade, 0.40 * collapse, canvas, 1.0, 0, dst=canvas)

    def _render_malevolent_shrine(self, canvas, style, elapsed, intensity, close_progress, timeline):
        now = self.domain_started_at + elapsed
        close = ease_in_out(close_progress)
        state = timeline["state"]
        progress = timeline["progress"]
        reveal = timeline["reveal"]
        opening = progress if state == DomainState.OPENING else 1.0
        shrine_form = (0.32 * progress) if state == DomainState.OPENING else reveal
        shrine_alpha = shrine_form * (1.0 - close)
        video_frame = self._read_video_background("MalevolentShrine", now)

        draw_background_image(canvas, self.backgrounds.get("MalevolentShrine"), alpha=0.12 * intensity * reveal * (1.0 - close))
        draw_background_image(canvas, video_frame, alpha=0.10 * intensity * reveal * (1.0 - close))
        draw_red_fog(canvas, self.red_fog, elapsed, intensity=(0.35 + 0.6 * reveal) * intensity * opening * (1.0 - close))

        red_wash = np.zeros_like(canvas)
        red_wash[:, :] = (0, 0, int(95 * intensity * (0.35 + 0.65 * reveal) * (1.0 - close)))
        cv2.addWeighted(red_wash, 0.10 * intensity * opening * (1.0 - close), canvas, 1.0, 0, dst=canvas)

        horizon = int(self.height * 0.72)
        cv2.rectangle(canvas, (0, horizon), (self.width, self.height), (0, 0, int(28 * intensity * reveal * (1.0 - close))), -1)
        draw_shrine_silhouette(
            canvas,
            center=(self.width // 2, int(self.height * (0.54 - 0.05 * shrine_form))),
            scale=0.72 + 0.18 * shrine_form,
            intensity=0.9 * shrine_alpha,
            pulse=np.sin(elapsed * 4.0),
        )

        if state == DomainState.REVEAL and not self.reveal_action_done and progress > 0.55:
            self._spawn_slash(intensity)
            self.reveal_action_done = True

        if state == DomainState.ACTIVE and now >= self.next_slash_at:
            if random.random() < 0.82 * intensity:
                self._spawn_slash(intensity)
            self.next_slash_at = now + random.uniform(0.16, 0.46)

        for slash in self.slashes:
            draw_slash_attack(canvas, slash, intensity=slash["intensity"] * (1.0 - close))

        if state == DomainState.ACTIVE and random.random() < 0.16 * intensity and close_progress <= 0:
            apply_rgb_glitch(canvas, intensity=random.uniform(0.18, 0.42) * intensity)

        if state == DomainState.ACTIVE and random.random() < 0.10 * intensity:
            draw_glitch(canvas, intensity=0.18 * intensity)

    def _render_hollow_purple(self, canvas, style, elapsed, intensity, close_progress, timeline):
        center = (self.width // 2, self.height // 2)
        close = ease_in_out(close_progress)
        state = timeline["state"]
        progress = timeline["progress"]
        reveal = timeline["reveal"]

        if state == DomainState.OPENING:
            orb_radius = int(min(self.width, self.height) * (0.035 + 0.04 * progress))
            draw_purple_atmosphere(canvas, elapsed, intensity=0.35 * intensity * progress)
            draw_radial_streaks(canvas, center, elapsed * 0.75, style["secondary"], intensity=0.18 * intensity * progress, count=10)
            draw_hollow_purple_orb(canvas, center, orb_radius, elapsed, intensity=0.85 * intensity)
            return

        orb_radius = int(min(self.width, self.height) * (0.075 + 0.22 * reveal))
        orb_radius = max(6, int(orb_radius * (1.0 - 0.88 * close)))

        draw_purple_atmosphere(canvas, elapsed, intensity=(0.45 + 0.4 * reveal) * intensity)
        draw_radial_streaks(canvas, center, elapsed * 0.9, style["secondary"], intensity=0.28 * intensity * reveal, count=16)
        draw_hollow_distortion_rings(canvas, center, elapsed, intensity=0.85 * intensity * reveal, close_progress=close_progress)
        draw_shockwaves(canvas, center, elapsed, style["color"], intensity=0.42 * intensity * reveal, interval=0.86)
        draw_hollow_energy_rings(canvas, center, int(orb_radius * (1.08 + 0.24 * reveal)), elapsed, intensity=intensity * reveal)
        draw_vortex(canvas, center, int(orb_radius * 3.25), style["secondary"], rotation=-elapsed * 1.35, rings=7, intensity=0.55 * intensity * reveal)
        draw_hollow_purple_orb(canvas, center, orb_radius, elapsed, intensity=intensity)

        if state in (DomainState.REVEAL, DomainState.ACTIVE):
            shockwave_radius = int((elapsed % 1.0) * 300)
            sw_alpha = 1.0 - (elapsed % 1.0)
            sw_color = tuple(int(c * sw_alpha * intensity * reveal) for c in style["color"])
            cv2.circle(canvas, center, max(1, shockwave_radius), sw_color, 3, cv2.LINE_AA)

        if state == DomainState.CLOSING:
            collapse_flash = np.zeros_like(canvas)
            cv2.circle(collapse_flash, center, int(orb_radius * (1.6 + close * 2.4)), style["secondary"], 1, cv2.LINE_AA)
            cv2.addWeighted(collapse_flash, 0.55 * (1.0 - close), canvas, 1.0, 0, dst=canvas)

    def _render_generic(self, canvas, style, elapsed, intensity, close_progress):
        center = (self.width // 2, self.height // 2)
        draw_vortex(canvas, center, int(260 * intensity * (1.0 - 0.65 * close_progress)), style["color"], rotation=elapsed, rings=6, intensity=intensity)

    def _draw_title(self, canvas, style, timeline, intensity, close_progress):
        if timeline["state"] == DomainState.OPENING:
            return

        reveal_scale, reveal_alpha = scale_fade(timeline["reveal"], start_scale=0.0, end_scale=1.0)
        close_scale = 1.0 - 0.18 * ease_in_out(close_progress)
        alpha = reveal_alpha * (1.0 - ease_in_out(close_progress))
        if alpha <= 0:
            return

        flicker = 1.0
        if self.domain == "MalevolentShrine":
            flicker = 0.78 + 0.22 * (random.random() if random.random() < 0.35 else 1.0)

        elapsed = timeline["domain_elapsed"]
        pulse = (1.0 + 0.035 * np.sin(elapsed * 3.2)) * flicker
        scale_push = 0.16 * (1.0 - reveal_scale)
        center_x = self.width // 2
        center_y = int(self.height * 0.42)
        y_offset = int((1.0 - reveal_scale) * 44)

        draw_glowing_text(
            canvas,
            "DOMAIN EXPANSION",
            (center_x, center_y - 56 + y_offset),
            font_scale=(1.55 + scale_push) * pulse * close_scale,
            color=style["color"],
            thickness=3,
            glow_layers=5,
            alpha=alpha,
        )
        draw_glowing_text(
            canvas,
            style["title"],
            (center_x, center_y + 42 + y_offset),
            font_scale=(1.16 + scale_push * 0.7) * pulse * close_scale,
            color=style["secondary"],
            thickness=2,
            glow_layers=4,
            alpha=alpha,
        )
