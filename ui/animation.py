import math


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def clamp01(value):
    return clamp(value, 0.0, 1.0)


def lerp(start, end, amount):
    amount = clamp01(amount)
    return start + (end - start) * amount


def ease_out_cubic(value):
    value = clamp01(value)
    return 1.0 - pow(1.0 - value, 3)


def ease_in_out(value):
    value = clamp01(value)
    return value * value * (3.0 - 2.0 * value)


def scale_fade(progress, start_scale=0.0, end_scale=1.0):
    eased = ease_out_cubic(progress)
    return lerp(start_scale, end_scale, eased), eased


def pulse(elapsed, speed=2.0, amount=0.05):
    return 1.0 + math.sin(elapsed * speed) * amount
