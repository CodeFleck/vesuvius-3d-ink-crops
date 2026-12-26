"""Errors the pipeline treats specially."""


class CropGeometryError(ValueError):
    """The surface geometry of one crop is degenerate. The volume run leaves that crop unpainted and goes on;
    so do the other CROP_ERRORS, and every other error stops the run."""


CROP_ERRORS = (CropGeometryError, ValueError, IndexError, ArithmeticError)  # one crop's numbers; numpy's LinAlgError is a ValueError
