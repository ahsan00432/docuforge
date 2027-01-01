"""Where one language's files go. English keeps the original folder names; other languages get their own."""
from pathlib import Path

from .languages import profile


def layout_for(out, language: str):
    """(bundle, temp, releases) for a language under the output root `out`."""
    out = Path(out)
    suffix = profile(language).folder_suffix
    return out / f"project_bundle{suffix}", out / f"temp{suffix}", out / f"releases{suffix}"
