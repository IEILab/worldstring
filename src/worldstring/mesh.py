from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Mesh:
    """Triangle mesh with normalized XYZ vertices and zero-based face indices."""

    vertices: np.ndarray
    faces: np.ndarray

    def export(self, path):
        """Write a triangle mesh as a Wavefront OBJ in normalized coordinates."""
        with Path(path).open("w", encoding="ascii") as stream:
            np.savetxt(stream, self.vertices, fmt="v %.8f %.8f %.8f")
            np.savetxt(stream, self.faces + 1, fmt="f %d %d %d")
