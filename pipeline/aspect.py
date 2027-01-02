"""Frame sizes for the three supported aspect ratios. 16:9 is the default."""

ASPECTS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}
DEFAULT = "16:9"


def frame_size(aspect: str):
    """(width, height) in pixels. Unknown values raise ValueError naming the valid ones."""
    if aspect not in ASPECTS:
        raise ValueError(f"aspect {aspect!r} is not supported; use one of: {', '.join(ASPECTS)}")
    return ASPECTS[aspect]


# Generated footage is made at this size, then scaled to the delivery frame (lanczos, cropped to fill).
# 360p and 480p keep the orientation and are even, as yuv420p needs.
GEN_SIZES = {
    "360p": {"16:9": (640, 360), "9:16": (360, 640), "1:1": (360, 360)},
    "480p": {"16:9": (854, 480), "9:16": (480, 854), "1:1": (480, 480)},
}


def gen_frame_size(aspect: str, gen_res: str):
    """(width, height) of the generated footage for an aspect ratio and a GEN_RES value."""
    if gen_res not in GEN_SIZES:
        raise ValueError(f"gen_res {gen_res!r} is not supported; use one of: {', '.join(GEN_SIZES)}")
    if aspect not in GEN_SIZES[gen_res]:
        raise ValueError(f"aspect {aspect!r} is not supported; use one of: {', '.join(GEN_SIZES[gen_res])}")
    return GEN_SIZES[gen_res][aspect]
