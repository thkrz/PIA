"""Project file: everything needed to redo a digitization, as plain TOML.

Stored next to the image as <image>.pia.toml. Paths are relative to the file.
"""

import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Project:
    image: str = ""
    colors: list[list[int]] = field(default_factory=list)  # seed RGB, class = index + 1
    eps: float = 10.0  # ΔE00 threshold
    mask: str = "auto"  # name in mask.METHODS
    mask_add: list[list[list[float]]] = field(default_factory=list)  # polygons [[col, row], ...]
    mask_sub: list[list[list[float]]] = field(default_factory=list)
    crs: str = "EPSG:4326"  # CRS of the GCP coordinates
    target_crs: str = ""  # empty: automatic
    cell_size: float = 0.0  # 0: automatic
    xticks: list[list[float]] = field(default_factory=list)  # [col, x]
    yticks: list[list[float]] = field(default_factory=list)  # [row, y]
    points: list[list[float]] = field(default_factory=list)  # [col, row, x, y]


def path_for(image: str | Path) -> Path:
    p = Path(image)
    return p.with_name(p.name + ".pia.toml")


def load(path: str | Path) -> Project:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    known = {f.name for f in fields(Project)}
    return Project(**{k: v for k, v in d.items() if k in known})


def save(p: Project, path: str | Path) -> None:
    # JSON scalars and arrays are valid TOML values
    lines = [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in asdict(p).items()]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
