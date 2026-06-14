import random
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: tuple[int, int, int]
    alpha: float
    life: float
    glow: bool = True
    behavior: str = "drift"
    drag: float = 0.985
    twinkle: float = 0.0
    trail_length: int = 0
    age: float = 0.0
    trail: deque = field(default_factory=deque)

    def update(self, dt, center=None):
        self.age += dt

        if self.trail_length > 0:
            self.trail.append((self.x, self.y))
            while len(self.trail) > self.trail_length:
                self.trail.popleft()

        if self.behavior == "spiral" and center is not None:
            dx = self.x - center[0]
            dy = self.y - center[1]
            distance = max(1.0, np.hypot(dx, dy))
            tangent_x = -dy / distance
            tangent_y = dx / distance
            pull_x = -dx / distance
            pull_y = -dy / distance
            self.vx += (tangent_x * 34.0 + pull_x * 18.0) * dt
            self.vy += (tangent_y * 34.0 + pull_y * 18.0) * dt
        elif self.behavior == "streak":
            self.vx *= 1.003
            self.vy *= 1.003

        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= self.drag
        self.vy *= self.drag

    @property
    def alive(self):
        return self.age < self.life and self.alpha > 0.01 and self.size > 0.1

    @property
    def fade(self):
        base = max(0.0, 1.0 - (self.age / max(self.life, 0.001)))
        if self.twinkle <= 0:
            return base

        twinkle = 0.72 + 0.28 * np.sin(self.age * self.twinkle * 12.0)
        return base * twinkle


class ParticleSystem:
    def __init__(self, max_particles=900):
        self.max_particles = max_particles
        self.particles = []

    def clear(self):
        self.particles.clear()

    def fade_all(self, factor=0.92):
        for particle in self.particles:
            particle.alpha *= factor

    def spawn(
        self,
        x,
        y,
        vx,
        vy,
        size,
        color,
        alpha=1.0,
        life=1.0,
        glow=True,
        behavior="drift",
        drag=0.985,
        twinkle=0.0,
        trail_length=0,
    ):
        while len(self.particles) >= self.max_particles:
            self.particles.pop(0)

        self.particles.append(
            Particle(
                x=float(x),
                y=float(y),
                vx=float(vx),
                vy=float(vy),
                size=float(size),
                color=color,
                alpha=float(alpha),
                life=float(life),
                glow=glow,
                behavior=behavior,
                drag=drag,
                twinkle=twinkle,
                trail_length=trail_length,
            )
        )

    def burst(
        self,
        x,
        y,
        count,
        color,
        speed_range=(80, 360),
        size_range=(2, 6),
        life_range=(0.6, 1.5),
        spread=np.pi * 2,
        direction=0.0,
        glow=True,
        behavior="drift",
        trail_length=0,
    ):
        for _ in range(count):
            angle = direction + random.uniform(-spread / 2, spread / 2)
            speed = random.uniform(*speed_range)
            self.spawn(
                x=x,
                y=y,
                vx=np.cos(angle) * speed,
                vy=np.sin(angle) * speed,
                size=random.uniform(*size_range),
                color=color,
                alpha=random.uniform(0.55, 1.0),
                life=random.uniform(*life_range),
                glow=glow,
                behavior=behavior,
                twinkle=random.uniform(0.4, 1.2),
                trail_length=trail_length,
            )

    def spawn_cosmic_dust(self, width, height, count, color, intensity=1.0):
        center_x = width / 2
        center_y = height / 2

        for _ in range(count):
            angle = random.uniform(0, np.pi * 2)
            radius = random.uniform(40, min(width, height) * 0.68)
            x = center_x + np.cos(angle) * radius
            y = center_y + np.sin(angle) * radius
            inward = random.uniform(12, 55) * intensity
            tangent = random.uniform(-55, 55) * intensity

            self.spawn(
                x=x,
                y=y,
                vx=(-np.cos(angle) * inward) + (-np.sin(angle) * tangent),
                vy=(-np.sin(angle) * inward) + (np.cos(angle) * tangent),
                size=random.uniform(1.0, 4.8),
                color=color,
                alpha=random.uniform(0.35, 0.9) * intensity,
                life=random.uniform(1.0, 2.8),
                glow=True,
                behavior="spiral",
                drag=random.uniform(0.985, 0.996),
                twinkle=random.uniform(0.6, 1.6),
                trail_length=random.randint(2, 6),
            )

    def spawn_light_streak(self, width, height, color, intensity=1.0):
        center_x = width / 2
        center_y = height / 2
        angle = random.uniform(0, np.pi * 2)
        distance = random.uniform(min(width, height) * 0.10, min(width, height) * 0.42)
        speed = random.uniform(420, 880) * intensity

        self.spawn(
            x=center_x + np.cos(angle) * distance,
            y=center_y + np.sin(angle) * distance,
            vx=np.cos(angle) * speed,
            vy=np.sin(angle) * speed,
            size=random.uniform(1.0, 2.6),
            color=color,
            alpha=random.uniform(0.45, 0.85) * intensity,
            life=random.uniform(0.35, 0.75),
            glow=True,
            behavior="streak",
            drag=0.997,
            twinkle=0.0,
            trail_length=random.randint(8, 16),
        )

    def spawn_inward_star_streak(self, width, height, color, intensity=1.0):
        center_x = width / 2
        center_y = height / 2
        angle = random.uniform(0, np.pi * 2)
        distance = random.uniform(min(width, height) * 0.42, np.hypot(width, height) * 0.66)
        speed = random.uniform(560, 1180) * intensity

        self.spawn(
            x=center_x + np.cos(angle) * distance,
            y=center_y + np.sin(angle) * distance,
            vx=-np.cos(angle) * speed,
            vy=-np.sin(angle) * speed,
            size=random.uniform(0.8, 2.2),
            color=color,
            alpha=random.uniform(0.5, 0.95) * intensity,
            life=random.uniform(0.45, 0.95),
            glow=True,
            behavior="streak",
            drag=1.002,
            twinkle=0.0,
            trail_length=random.randint(12, 22),
        )

    def spawn_embers(self, width, height, count, intensity=1.0):
        ember_colors = [
            (0, 40, 255),
            (0, 80, 255),
            (15, 120, 255),
            (30, 30, 180),
        ]

        for _ in range(count):
            x = random.uniform(0, width)
            y = random.uniform(height * 0.58, height + 40)
            drift = random.uniform(-35, 35) * intensity
            rise = random.uniform(-180, -55) * intensity
            self.spawn(
                x=x,
                y=y,
                vx=drift,
                vy=rise,
                size=random.uniform(1.2, 4.6),
                color=random.choice(ember_colors),
                alpha=random.uniform(0.45, 0.95) * intensity,
                life=random.uniform(0.8, 2.2),
                glow=True,
                behavior="ember",
                drag=random.uniform(0.988, 0.997),
                twinkle=random.uniform(0.8, 1.9),
                trail_length=random.randint(1, 4),
            )

    def spawn_blood_sparks(self, width, height, count, intensity=1.0):
        for _ in range(count):
            angle = random.choice((random.uniform(-0.9, -0.35), random.uniform(np.pi + 0.35, np.pi + 0.9)))
            speed = random.uniform(260, 620) * intensity
            self.spawn(
                x=random.uniform(width * 0.15, width * 0.85),
                y=random.uniform(height * 0.18, height * 0.82),
                vx=np.cos(angle) * speed,
                vy=np.sin(angle) * speed,
                size=random.uniform(1.0, 2.8),
                color=(0, random.randint(25, 80), 255),
                alpha=random.uniform(0.55, 1.0) * intensity,
                life=random.uniform(0.25, 0.65),
                glow=True,
                behavior="streak",
                drag=0.994,
                trail_length=random.randint(5, 11),
            )

    def spawn_hollow_purple_spiral(self, width, height, count, intensity=1.0):
        center_x = width / 2
        center_y = height / 2
        colors = [
            (255, 0, 255),
            (255, 70, 210),
            (200, 40, 255),
            (255, 150, 255),
        ]

        for _ in range(count):
            angle = random.uniform(0, np.pi * 2)
            radius = random.uniform(min(width, height) * 0.20, min(width, height) * 0.72)
            x = center_x + np.cos(angle) * radius
            y = center_y + np.sin(angle) * radius

            inward = random.uniform(38, 120) * intensity
            tangent = random.choice((-1, 1)) * random.uniform(90, 230) * intensity
            self.spawn(
                x=x,
                y=y,
                vx=(-np.cos(angle) * inward) + (-np.sin(angle) * tangent),
                vy=(-np.sin(angle) * inward) + (np.cos(angle) * tangent),
                size=random.uniform(1.4, 5.4),
                color=random.choice(colors),
                alpha=random.uniform(0.45, 0.95) * intensity,
                life=random.uniform(0.8, 1.8),
                glow=True,
                behavior="spiral",
                drag=random.uniform(0.988, 0.997),
                twinkle=random.uniform(0.7, 1.7),
                trail_length=random.randint(4, 9),
            )

    def stream_from_edges(self, width, height, count, color):
        for _ in range(count):
            edge = random.choice(("top", "right", "bottom", "left"))

            if edge == "top":
                x, y = random.uniform(0, width), -10
                vx, vy = random.uniform(-25, 25), random.uniform(70, 170)
            elif edge == "right":
                x, y = width + 10, random.uniform(0, height)
                vx, vy = random.uniform(-170, -70), random.uniform(-25, 25)
            elif edge == "bottom":
                x, y = random.uniform(0, width), height + 10
                vx, vy = random.uniform(-25, 25), random.uniform(-170, -70)
            else:
                x, y = -10, random.uniform(0, height)
                vx, vy = random.uniform(70, 170), random.uniform(-25, 25)

            self.spawn(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                size=random.uniform(1.5, 4.5),
                color=color,
                alpha=random.uniform(0.35, 0.85),
                life=random.uniform(1.0, 2.3),
                glow=True,
                twinkle=random.uniform(0.4, 1.0),
                trail_length=3,
            )

    def update(self, dt, center=None):
        for particle in self.particles:
            particle.update(dt, center=center)

        self.particles = [particle for particle in self.particles if particle.alive]

    def draw(self, frame, glow_strength=0.45):
        if not self.particles:
            return frame

        glow_layer = np.zeros_like(frame)

        for particle in self.particles:
            fade = particle.fade * particle.alpha
            if fade <= 0:
                continue

            x = int(particle.x)
            y = int(particle.y)
            radius = max(1, int(particle.size * (0.7 + fade * 0.65)))
            color = tuple(int(channel * fade) for channel in particle.color)

            if particle.trail:
                points = list(particle.trail)
                for index in range(1, len(points)):
                    trail_alpha = fade * (index / len(points)) * 0.55
                    trail_color = tuple(int(channel * trail_alpha) for channel in particle.color)
                    cv2.line(
                        frame,
                        (int(points[index - 1][0]), int(points[index - 1][1])),
                        (int(points[index][0]), int(points[index][1])),
                        trail_color,
                        1,
                        cv2.LINE_AA,
                    )

            if particle.glow:
                glow_radius = max(radius + 2, int(radius * 3.5))
                cv2.circle(glow_layer, (x, y), glow_radius, color, -1, cv2.LINE_AA)

            cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)

        cv2.addWeighted(glow_layer, glow_strength, frame, 1.0, 0, dst=frame)
        return frame
