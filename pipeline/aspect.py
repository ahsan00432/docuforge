"""Frame sizes for the three supported aspect ratios. 16:9 is the default."""

ASPECTS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}
DEFAULT = "16:9"


def frame_size(aspect: str):
    """(width, height) in pixels. Unknown values raise ValueError naming the valid ones."""
    if aspect not in ASPECTS:
        raise ValueError(f"aspect {aspect!r} is not supported; use one of: {', '.join(ASPECTS)}")
    return ASPECTS[aspect]
