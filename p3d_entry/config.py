"""Configuration loading for the 3D ink entry. One JSON file, one set of settings for every scroll."""
from __future__ import annotations

import json
import os


# Every setting the program knows. A misspelt one would otherwise be ignored without a word.
KNOWN = {
    "": "cube voxel_size_um dense_stride dense_half page_finder surfaces slab reader orientation painting volume runtime",
    "page_finder": "body_checkpoint head_checkpoint chunk_points amp",
    "surfaces": "variant thr max_jump min_frac min_cols thr_weak min_attach max_angle complete axis_smooth_z fibre_side_max_cos fibre_side_min_vote",
    "slab": "step_voxels n_planes smooth_sigma cut min_px",
    "reader": "name weights planes order batch_size amp only_needed_tiles tile_step trim_overhang",
    "painting": "half_width",
    "volume": "crop_edge stride crop_margin output_chunk blend_window blend_floor_voxels skip_crop_nonzero_fraction_below "
              "skip_crop_std_below max_failed_crop_fraction max_failed_crops_before_stop first_crops_all_failed_stop "
              "failed_crop_fraction_for_error_exit",
    "runtime": "threads seed workers"}


def check_names(cfg: dict) -> None:
    """Refuse a setting the program does not know. Names that start with _ are free for notes."""
    for part, names in KNOWN.items():
        block = cfg if not part else cfg.get(part, {})
        if not isinstance(block, dict):
            raise ValueError(f"config.json: {part} must be a group of settings in braces")
        for key in block:
            if key not in names.split() and not key.startswith("_"):
                raise ValueError(f"config.json: unknown setting {part + '.' if part else ''}{key}. Known here: {', '.join(names.split())}")

    variant = str(cfg.get("surfaces", {}).get("variant", "base")).lower()
    if variant not in ("base", "weak", "tilt", "tiltweak", "axis"):
        raise ValueError(f"config.json: surfaces.variant must be axis, base, tilt, weak or tiltweak, not {variant!r}")


def load_config(path: str) -> dict:
    """Read config.json. Relative paths inside it resolve against the config file's folder."""
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    check_names(cfg)
    cfg["_config_path"] = path
    cfg["_config_dir"] = os.path.dirname(path)
    return cfg


def resolve_path(cfg: dict, value: str) -> str:
    """A path from the config, relative to the config file unless absolute."""
    if value is None:
        raise ValueError("a required path is missing from config.json")
    if os.path.isabs(value):
        return value
    return os.path.normpath(os.path.join(cfg["_config_dir"], value))


def get(cfg: dict, *keys, default=None):
    """Nested lookup with a default."""
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur
