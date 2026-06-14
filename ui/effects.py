import random

import cv2
import numpy as np


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def ease_out_cubic(value):
    value = clamp(value)
    return 1.0 - pow(1.0 - value, 3)


def ease_in_out(value):
    value = clamp(value)
    return value * value * (3.0 - 2.0 * value)


def make_canvas(width, height):
    return np.zeros((height, width, 3), dtype=np.uint8)


def apply_fade(frame, amount):
    amount = clamp(amount)
    if amount <= 0:
        return frame

    black = np.zeros_like(frame)
    return cv2.addWeighted(frame, 1.0 - amount, black, amount, 0)


def apply_camera_shake(frame, strength):
    strength = int(max(0, strength))
    if strength <= 0:
        return frame

    shake_x = random.randint(-strength, strength)
    shake_y = random.randint(-strength, strength)
    transform = np.float32([[1, 0, shake_x], [0, 1, shake_y]])
    return cv2.warpAffine(
        frame,
        transform,
        (frame.shape[1], frame.shape[0]),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def apply_zoom(frame, zoom=1.0):
    if abs(zoom - 1.0) < 0.002:
        return frame

    height, width = frame.shape[:2]
    new_w = max(1, int(width / zoom))
    new_h = max(1, int(height / zoom))
    x1 = (width - new_w) // 2
    y1 = (height - new_h) // 2
    cropped = frame[y1:y1 + new_h, x1:x1 + new_w]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)


def draw_glowing_text(
    frame,
    text,
    center,
    font_scale,
    color,
    thickness=2,
    glow_layers=4,
    alpha=1.0,
    font=cv2.FONT_HERSHEY_DUPLEX,
):
    alpha = clamp(alpha)
    if alpha <= 0:
        return

    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = int(center[0] - text_w / 2)
    y = int(center[1] + text_h / 2)

    text_layer = np.zeros_like(frame)
    for layer in range(glow_layers, 0, -1):
        text_layer.fill(0)
        glow_thickness = thickness + layer * 4
        glow_alpha = alpha * (0.055 + layer * 0.035)
        cv2.putText(text_layer, text, (x, y), font, font_scale, color, glow_thickness, cv2.LINE_AA)
        cv2.addWeighted(text_layer, glow_alpha, frame, 1.0, 0, dst=frame)

    text_layer.fill(0)
    cv2.putText(text_layer, text, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(text_layer, text, (x, y), font, font_scale, color, max(1, thickness - 1), cv2.LINE_AA)
    cv2.addWeighted(text_layer, alpha, frame, 1.0, 0, dst=frame)


def draw_scanlines(frame, opacity=0.13, spacing=5):
    if opacity <= 0:
        return

    line_layer = np.zeros_like(frame)
    for y in range(0, frame.shape[0], spacing):
        cv2.line(line_layer, (0, y), (frame.shape[1], y), (70, 80, 90), 1)

    cv2.addWeighted(line_layer, opacity, frame, 1.0, 0, dst=frame)


def draw_hud_frame(frame, color=(255, 110, 35), intensity=1.0):
    height, width = frame.shape[:2]
    intensity = clamp(intensity)
    color = tuple(int(channel * intensity) for channel in color)

    margin = 34
    corner = 92
    thickness = 2

    points = [
        ((margin, margin), (margin + corner, margin)),
        ((margin, margin), (margin, margin + corner)),
        ((width - margin, margin), (width - margin - corner, margin)),
        ((width - margin, margin), (width - margin, margin + corner)),
        ((margin, height - margin), (margin + corner, height - margin)),
        ((margin, height - margin), (margin, height - margin - corner)),
        ((width - margin, height - margin), (width - margin - corner, height - margin)),
        ((width - margin, height - margin), (width - margin, height - margin - corner)),
    ]

    for start, end in points:
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)

    cv2.rectangle(frame, (margin + 16, margin + 16), (width - margin - 16, height - margin - 16), color, 1)
    draw_scanlines(frame, opacity=0.045)


def draw_status_panel(frame, gesture, confidence, state="NORMAL", activation_level=0.0):
    panel_x, panel_y = 52, 58
    panel_w, panel_h = 500, 160
    color = (255, 120, 35) if state == "NORMAL" else (255, 180, 80)

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (5, 9, 14), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)

    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), color, 1)
    cv2.line(frame, (panel_x, panel_y + 38), (panel_x + panel_w, panel_y + 38), color, 1, cv2.LINE_AA)

    cv2.putText(frame, f"DOMAIN STATE: {state}", (panel_x + 18, panel_y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"GESTURE: {gesture}", (panel_x + 18, panel_y + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (230, 240, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"CONFIDENCE: {confidence}", (panel_x + 18, panel_y + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (170, 225, 255), 1, cv2.LINE_AA)

    bar_x, bar_y = panel_x + 18, panel_y + 132
    bar_w, bar_h = panel_w - 36, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (35, 40, 52), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * clamp(activation_level)), bar_y + bar_h), (255, 170, 80), -1)


def draw_webcam_hud(canvas, webcam_frame, width=300, height=200, margin=28):
    screen_h, screen_w = canvas.shape[:2]
    x2 = screen_w - margin
    y2 = screen_h - margin
    x1 = x2 - width
    y1 = y2 - height

    feed = cv2.resize(webcam_frame, (width, height), interpolation=cv2.INTER_AREA)
    canvas[y1:y2, x1:x2] = feed

    border_color = (110, 220, 255)
    cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), border_color, 2)
    cv2.rectangle(canvas, (x1 - 9, y1 - 9), (x2 + 9, y2 + 9), (255, 120, 35), 1)
    cv2.putText(canvas, "HAND FEED", (x1, y1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, border_color, 1, cv2.LINE_AA)


def draw_starfield(frame, stars, elapsed, color=(255, 190, 90), intensity=1.0, pull=0.0):
    height, width = frame.shape[:2]
    center_x, center_y = width / 2, height / 2

    for sx, sy, speed, size, phase in stars:
        px = (sx + elapsed * speed * 0.018) % width
        py = (sy + elapsed * speed * 0.008) % height

        dx = px - center_x
        dy = py - center_y
        px += dx * pull * 0.04 * np.sin(elapsed * 0.7 + phase)
        py += dy * pull * 0.04 * np.cos(elapsed * 0.5 + phase)

        twinkle = 0.35 + 0.65 * abs(np.sin(elapsed * (0.8 + speed * 0.006) + phase))
        depth = clamp(twinkle * intensity)
        star_color = tuple(int(channel * depth) for channel in color)
        cv2.circle(frame, (int(px), int(py)), max(1, int(size)), star_color, -1, cv2.LINE_AA)

        tail = int((8 + pull * 15) * depth)
        if tail > 2:
            cv2.line(
                frame,
                (int(px), int(py)),
                (int(px - dx * 0.006 * tail), int(py - dy * 0.006 * tail)),
                star_color,
                1,
                cv2.LINE_AA,
            )


def draw_nebula_clouds(frame, clouds, elapsed, intensity=1.0):
    if intensity <= 0:
        return

    height, width = frame.shape[:2]
    scale = 0.35
    small_w = max(1, int(width * scale))
    small_h = max(1, int(height * scale))
    overlay = np.zeros((small_h, small_w, 3), dtype=np.uint8)

    for cx, cy, radius, color, speed, phase in clouds:
        drift_x = np.sin(elapsed * speed + phase) * 34
        drift_y = np.cos(elapsed * speed * 0.7 + phase) * 24
        x = int(((cx + drift_x) % width) * scale)
        y = int(((cy + drift_y) % height) * scale)
        alpha_scale = 0.4 + 0.6 * abs(np.sin(elapsed * speed * 0.8 + phase))
        nebula_color = tuple(int(channel * alpha_scale * intensity) for channel in color)
        cv2.circle(overlay, (x, y), max(1, int(radius * scale)), nebula_color, -1, cv2.LINE_AA)

    overlay = cv2.GaussianBlur(overlay, (0, 0), 13)
    overlay = cv2.resize(overlay, (width, height), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(overlay, 0.28 * clamp(intensity), frame, 1.0, 0, dst=frame)


def draw_background_image(frame, image, alpha=0.35):
    if image is None or alpha <= 0:
        return

    cv2.addWeighted(image, clamp(alpha), frame, 1.0, 0, dst=frame)


def draw_red_fog(frame, fog_layers, elapsed, intensity=1.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    height, width = frame.shape[:2]
    scale = 0.32
    small = np.zeros((max(1, int(height * scale)), max(1, int(width * scale)), 3), dtype=np.uint8)

    for x, y, radius, speed, phase, color in fog_layers:
        drift_x = np.sin(elapsed * speed + phase) * width * 0.05
        drift_y = np.cos(elapsed * speed * 0.7 + phase) * height * 0.035
        center = (int(((x + drift_x) % width) * scale), int(((y + drift_y) % height) * scale))
        cv2.circle(small, center, max(2, int(radius * scale)), color, -1, cv2.LINE_AA)

    small = cv2.GaussianBlur(small, (0, 0), 17)
    fog = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(fog, 0.42 * intensity, frame, 1.0, 0, dst=frame)


def draw_shrine_silhouette(frame, center, scale, intensity=1.0, pulse=0.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    cx, cy = center
    s = float(scale) * (1.0 + 0.025 * pulse)
    dark = (2, 3, 8)
    red = (0, 20, 180)
    glow = np.zeros_like(frame)

    roof_w = int(460 * s)
    roof_h = int(85 * s)
    body_w = int(300 * s)
    body_h = int(190 * s)
    base_y = int(cy + 150 * s)
    roof_y = int(cy - 40 * s)

    roof = np.array(
        [
            [cx - roof_w // 2, roof_y],
            [cx - int(roof_w * 0.34), roof_y - roof_h],
            [cx, roof_y - int(roof_h * 1.28)],
            [cx + int(roof_w * 0.34), roof_y - roof_h],
            [cx + roof_w // 2, roof_y],
            [cx + int(roof_w * 0.38), roof_y + int(roof_h * 0.34)],
            [cx - int(roof_w * 0.38), roof_y + int(roof_h * 0.34)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(glow, [roof], red, cv2.LINE_AA)
    cv2.rectangle(glow, (cx - body_w // 2, roof_y), (cx + body_w // 2, base_y), red, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), 23)
    cv2.addWeighted(glow, 0.55 * intensity, frame, 1.0, 0, dst=frame)

    cv2.fillPoly(frame, [roof], dark, cv2.LINE_AA)
    cv2.rectangle(frame, (cx - body_w // 2, roof_y), (cx + body_w // 2, base_y), dark, -1)

    pillar_w = max(5, int(26 * s))
    for px in (cx - int(110 * s), cx + int(110 * s)):
        cv2.rectangle(frame, (px - pillar_w // 2, roof_y + int(28 * s)), (px + pillar_w // 2, base_y), (0, 8, 55), -1)

    mouth_y = int(cy + 58 * s)
    cv2.ellipse(frame, (cx, mouth_y), (int(112 * s), int(60 * s)), 0, 0, 180, (18, 18, 30), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, mouth_y + int(4 * s)), (int(100 * s), int(45 * s)), 0, 0, 180, (0, 0, 0), -1, cv2.LINE_AA)

    for offset in range(-80, 81, 32):
        tip = (cx + int(offset * s), mouth_y + int(12 * s))
        left = (tip[0] - int(10 * s), mouth_y - int(26 * s))
        right = (tip[0] + int(10 * s), mouth_y - int(26 * s))
        cv2.fillPoly(frame, [np.array([left, tip, right], dtype=np.int32)], (210, 220, 230), cv2.LINE_AA)

    horn_color = (12, 12, 22)
    cv2.ellipse(frame, (cx - int(150 * s), roof_y - int(72 * s)), (int(50 * s), int(105 * s)), -20, 205, 340, horn_color, max(3, int(10 * s)), cv2.LINE_AA)
    cv2.ellipse(frame, (cx + int(150 * s), roof_y - int(72 * s)), (int(50 * s), int(105 * s)), 20, 200, 335, horn_color, max(3, int(10 * s)), cv2.LINE_AA)


def draw_slash_attack(frame, slash, intensity=1.0):
    age = slash["age"]
    life = slash["life"]
    progress = clamp(age / max(life, 0.001))
    alpha = np.sin(progress * np.pi) * clamp(intensity)
    if alpha <= 0:
        return

    x, y = slash["x"], slash["y"]
    length = slash["length"]
    angle = slash["angle"]
    dx = np.cos(angle)
    dy = np.sin(angle)
    p1 = (int(x - dx * length * 0.5), int(y - dy * length * 0.5))
    p2 = (int(x + dx * length * 0.5), int(y + dy * length * 0.5))
    normal = (-dy, dx)

    glow = np.zeros_like(frame)
    for spread, thickness, weight in ((18, 12, 0.18), (9, 7, 0.32), (0, 3, 0.95)):
        q1 = (int(p1[0] + normal[0] * spread), int(p1[1] + normal[1] * spread))
        q2 = (int(p2[0] + normal[0] * spread), int(p2[1] + normal[1] * spread))
        color = (0, int(45 * alpha), int(255 * alpha))
        cv2.line(glow, q1, q2, color, thickness, cv2.LINE_AA)
        cv2.addWeighted(glow, weight * alpha, frame, 1.0, 0, dst=frame)
        glow.fill(0)

    cv2.line(frame, p1, p2, (240, 245, 255), 1, cv2.LINE_AA)


def apply_rgb_glitch(frame, intensity=0.35):
    intensity = clamp(intensity)
    if intensity <= 0:
        return frame

    b, g, r = cv2.split(frame)
    offset = max(1, int(8 * intensity))
    r = np.roll(r, offset, axis=1)
    b = np.roll(b, -offset, axis=1)
    glitched = cv2.merge((b, g, r))
    cv2.addWeighted(glitched, 0.35 * intensity, frame, 1.0 - 0.35 * intensity, 0, dst=frame)

    height, width = frame.shape[:2]
    for _ in range(int(4 + 8 * intensity)):
        y = random.randint(0, height - 2)
        strip_h = random.randint(1, max(2, int(8 * intensity)))
        shift = random.randint(-int(35 * intensity), int(35 * intensity))
        frame[y:y + strip_h] = np.roll(frame[y:y + strip_h], shift, axis=1)

    return frame


def draw_vortex(frame, center, radius, color, rotation=0.0, rings=9, intensity=1.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    for index in range(rings):
        ring_radius = int(radius * (index + 1) / rings)
        if ring_radius <= 0:
            continue

        phase = rotation * (70 + index * 9) + index * 28
        start_angle = int(phase % 360)
        end_angle = start_angle + int(190 + 55 * np.sin(rotation + index))
        thickness = max(1, int((4 - index * 0.22) * intensity))
        ring_color = tuple(int(channel * intensity * (0.62 + index / (rings * 2))) for channel in color)
        cv2.ellipse(frame, center, (ring_radius, max(16, ring_radius // 2)), start_angle, 0, end_angle, ring_color, thickness, cv2.LINE_AA)


def draw_void_core(frame, center, radius, color, intensity=1.0):
    overlay = frame.copy()
    cv2.circle(overlay, center, int(radius * 1.28), color, 2, cv2.LINE_AA)
    cv2.circle(overlay, center, int(radius * 0.86), (8, 10, 18), -1, cv2.LINE_AA)
    cv2.circle(overlay, center, int(radius * 0.38), (0, 0, 0), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.78 * clamp(intensity), frame, 1.0 - 0.78 * clamp(intensity), 0, dst=frame)


def draw_shockwaves(frame, center, elapsed, color, intensity=1.0, interval=0.72):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    max_radius = int(np.hypot(frame.shape[1], frame.shape[0]) * 0.56)
    for index in range(4):
        phase = ((elapsed / interval) + index * 0.28) % 1.0
        radius = int(phase * max_radius)
        alpha = (1.0 - phase) * intensity
        if radius <= 8 or alpha <= 0.03:
            continue

        overlay = np.zeros_like(frame)
        wave_color = tuple(int(channel * alpha) for channel in color)
        cv2.circle(overlay, center, radius, wave_color, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.5, frame, 1.0, 0, dst=frame)


def draw_radial_streaks(frame, center, elapsed, color, intensity=1.0, count=34):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    rng = random.Random(int(elapsed * 24))
    height, width = frame.shape[:2]
    max_radius = int(np.hypot(width, height) * 0.62)
    for _ in range(count):
        angle = rng.uniform(0, np.pi * 2)
        start = rng.uniform(40, max_radius * 0.35)
        length = rng.uniform(140, 420) * intensity
        x1 = int(center[0] + np.cos(angle) * start)
        y1 = int(center[1] + np.sin(angle) * start)
        x2 = int(center[0] + np.cos(angle) * (start + length))
        y2 = int(center[1] + np.sin(angle) * (start + length))
        streak_color = tuple(int(channel * rng.uniform(0.28, 0.75) * intensity) for channel in color)
        cv2.line(frame, (x1, y1), (x2, y2), streak_color, 1, cv2.LINE_AA)


def draw_ink_splatter(frame, splatters, elapsed, intensity=1.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    overlay = np.zeros_like(frame)
    pulse = 0.84 + 0.16 * np.sin(elapsed * 1.4)
    for x, y, radius, color, phase in splatters:
        r = int(radius * (0.92 + 0.1 * np.sin(elapsed * 0.8 + phase)))
        splatter_color = tuple(int(channel * pulse * intensity) for channel in color)
        cv2.circle(overlay, (int(x), int(y)), max(2, r), splatter_color, -1, cv2.LINE_AA)

    overlay = cv2.GaussianBlur(overlay, (0, 0), 2)
    cv2.addWeighted(overlay, 0.48 * intensity, frame, 1.0, 0, dst=frame)


def draw_slashes(frame, elapsed, color=(0, 0, 255), count=8):
    height, width = frame.shape[:2]
    rng = random.Random(int(elapsed * 16))

    for _ in range(count):
        x = rng.randint(-100, width)
        y = rng.randint(80, height - 80)
        length = rng.randint(180, 480)
        thickness = rng.randint(1, 4)
        cv2.line(frame, (x, y), (x + length, y - rng.randint(80, 260)), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x + 8, y + 7), (x + length + 8, y - rng.randint(80, 260) + 7), (255, 255, 255), 1, cv2.LINE_AA)


def draw_glitch(frame, intensity=0.4):
    height, width = frame.shape[:2]
    strips = int(8 + intensity * 18)

    for _ in range(strips):
        y = random.randint(0, height - 2)
        strip_h = random.randint(2, max(3, int(12 * intensity)))
        offset = random.randint(-int(35 * intensity), int(35 * intensity))
        frame[y:y + strip_h] = np.roll(frame[y:y + strip_h], offset, axis=1)

        if random.random() < intensity * 0.35:
            x = random.randint(0, width - 1)
            cv2.rectangle(frame, (x, y), (min(width - 1, x + random.randint(20, 120)), y + strip_h), (0, 0, 255), -1)


def draw_energy_orb(frame, center, radius, color):
    overlay = frame.copy()
    for scale, alpha in ((2.3, 0.13), (1.55, 0.22), (1.0, 0.85)):
        cv2.circle(overlay, center, int(radius * scale), color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)

    cv2.circle(frame, center, max(2, int(radius * 0.28)), (255, 255, 255), -1, cv2.LINE_AA)


def draw_purple_atmosphere(frame, elapsed, intensity=1.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    height, width = frame.shape[:2]
    center = (width // 2, height // 2)
    max_radius = int(np.hypot(width, height) * 0.56)

    glow = np.zeros_like(frame)
    for index, scale in enumerate((1.0, 0.68, 0.38)):
        pulse = 0.84 + 0.16 * np.sin(elapsed * (1.2 + index * 0.45))
        radius = int(max_radius * scale * pulse)
        color = (int(80 * intensity), 0, int(95 * intensity))
        cv2.circle(glow, center, radius, color, -1, cv2.LINE_AA)

    glow = cv2.GaussianBlur(glow, (0, 0), 39)
    cv2.addWeighted(glow, 0.22 * intensity, frame, 1.0, 0, dst=frame)


def draw_hollow_purple_orb(frame, center, radius, elapsed, intensity=1.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    pulse = 0.88 + 0.12 * np.sin(elapsed * 5.5)
    radius = max(4, int(radius * pulse))
    orb_layer = np.zeros_like(frame)

    layers = [
        (2.7, (130, 0, 150), 0.18),
        (1.85, (255, 0, 255), 0.28),
        (1.18, (255, 80, 230), 0.54),
        (0.58, (255, 220, 255), 0.95),
    ]

    for scale, color, alpha in layers:
        orb_layer.fill(0)
        cv2.circle(orb_layer, center, int(radius * scale), color, -1, cv2.LINE_AA)
        cv2.addWeighted(orb_layer, alpha * intensity, frame, 1.0, 0, dst=frame)

    cv2.circle(frame, center, int(radius * 0.24), (255, 245, 255), -1, cv2.LINE_AA)


def draw_hollow_energy_rings(frame, center, radius, elapsed, intensity=1.0):
    intensity = clamp(intensity)
    if intensity <= 0:
        return

    for index in range(7):
        ring_radius = int(radius * (1.15 + index * 0.36 + 0.08 * np.sin(elapsed * 2.2 + index)))
        angle = elapsed * (58 + index * 8) + index * 31
        axes = (ring_radius, max(10, int(ring_radius * (0.30 + 0.08 * np.sin(elapsed + index)))))
        color_mix = 0.65 + 0.35 * np.sin(elapsed * 1.8 + index)
        color = (255, int(45 * color_mix), 255)
        thickness = max(1, int(3 * intensity) - index // 3)
        cv2.ellipse(frame, center, axes, angle, 0, 265, color, thickness, cv2.LINE_AA)


def draw_hollow_distortion_rings(frame, center, elapsed, intensity=1.0, close_progress=0.0):
    intensity = clamp(intensity)
    close_factor = 1.0 - clamp(close_progress)
    if intensity <= 0 or close_factor <= 0:
        return

    max_radius = int(min(frame.shape[:2]) * 0.48)
    for index in range(5):
        phase = ((elapsed * 0.9) + index * 0.22) % 1.0
        radius = int((0.12 + phase * 0.88) * max_radius * close_factor)
        alpha = (1.0 - phase) * intensity
        if radius <= 5 or alpha <= 0.03:
            continue

        ring = np.zeros_like(frame)
        color = (int(180 * alpha), int(35 * alpha), int(255 * alpha))
        cv2.circle(ring, center, radius, color, 2, cv2.LINE_AA)
        cv2.addWeighted(ring, 0.65, frame, 1.0, 0, dst=frame)
