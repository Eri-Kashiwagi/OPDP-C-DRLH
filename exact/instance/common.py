"""Route timing, payload, energy and insertion feasibility calculations."""
import math


def calc_dis(x1, y1, x2, y2):
    return round(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2), 4)
