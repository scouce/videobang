"""Declarative field catalog: metrics, dimensions, components, units and transforms.

Every number that reaches the UI or the audit JSON must be traceable to an entry in
this module. The keys are English and stable (they are part of the JSON contract);
the human-facing labels are Spanish.

Design rules:

* A *metric* is a raw scalar measured per shot (aggregated from samples).
* A *component* maps one metric onto ``[0, 1]`` through a declared ``mode`` and
  ``transform``. Components that are non-monotonic use a target band.
* A *dimension* is a weighted blend of components and is the unit that the user
  weights in the preference controls.
* Nothing here reads a file or depends on config; the absolute ranges live in
  ``config["ranges"]`` and are referenced through ``range_key``.
"""

from __future__ import annotations

from typing import Any

DIMENSION_ORDER: tuple[str, ...] = (
    "sharpness",
    "exposure",
    "contrast",
    "stability",
    "motion",
    "color",
    "texture",
    "duration",
)

ANALYSIS = "analysis resolution"


def _percentile_metric(label: str, description: str) -> dict[str, Any]:
    """Build a luminance-percentile field entry (seven of them share this shape)."""
    return {
        "label": label,
        "unit": "luminance [0,1]",
        "description": description,
        "aggregation": "median",
        "measured_on": ANALYSIS,
    }


FIELD_CATALOG: dict[str, dict[str, Any]] = {
    "variance_laplacian": {
        "label": "Variance of the Laplacian",
        "unit": "var(Laplacian), 0-255 scale of the Y plane",
        "description": (
            "High-frequency energy. Classic sharpness proxy; "
            "rises with fine detail."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "tenengrad": {
        "label": "Tenengrad",
        "unit": "mean(∇²), 0-255 scale",
        "description": (
            "Mean squared Sobel gradient magnitude. Second focus proxy."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "edge_density": {
        "label": "Edge density",
        "unit": "fraction of pixels [0,1]",
        "description": (
            "Proportion of pixels marked by Canny. Detects empty or "
            "textured shots."
        ),
        "aggregation": "mean",
        "measured_on": ANALYSIS,
    },
    "mean": {
        "label": "Mean luminance",
        "unit": "luminance [0,1]",
        "description": (
            "Median luminance of the Y plane. Used for the deviation from mid-grey."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "std": {
        "label": "Luminance deviation",
        "unit": "luminance [0,1]",
        "description": (
            "Global contrast of the shot. Low = washed out; high = hard contrast."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "p01": _percentile_metric("Percentile 1", "Deep shadow."),
    "p05": _percentile_metric("Percentile 5", "Shadow."),
    "p25": _percentile_metric("Percentile 25", "Lower quartile."),
    "p50": _percentile_metric("Percentile 50", "Median."),
    "p75": _percentile_metric("Percentile 75", "Upper quartile."),
    "p95": _percentile_metric("Percentile 95", "High light."),
    "p99": _percentile_metric("Percentile 99", "Extreme high light."),
    "black_clip": {
        "label": "Black clipping",
        "unit": "fraction of pixels [0,1]",
        "description": (
            "Pixels below ``clip_low``. Unrecoverable clipping."
        ),
        "aggregation": "mean",
        "measured_on": ANALYSIS,
    },
    "white_clip": {
        "label": "White clipping",
        "unit": "fraction of pixels [0,1]",
        "description": (
            "Pixels above ``clip_high``. Unrecoverable clipping."
        ),
        "aggregation": "mean",
        "measured_on": ANALYSIS,
    },
    "entropy": {
        "label": "Histogram entropy",
        "unit": "normalised bits [0,1]",
        "description": (
            "Tonal richness. Low = flat or clipped shot; high = wide distribution."
        ),
        "aggregation": "median",
        "measured_on": "64-bin histogram",
    },
    "local_contrast": {
        "label": "Local contrast",
        "unit": "std of luminance per 8x8 block [0,1]",
        "description": (
            "Micro-contrast texture. Distinguishes real detail from a smooth image."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "saturation_mean": {
        "label": "Mean saturation",
        "unit": "saturation HSV [0,1]",
        "description": (
            "Mean chroma. Neither grey nor neon; scored against a target band."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "saturation_std": {
        "label": "Saturation dispersion",
        "unit": "saturation HSV [0,1]",
        "description": "Colour variety within the shot.",
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "colorfulness": {
        "label": "Colorfulness (Hasler-Süsstrunk)",
        "unit": "normalised index, typically 0.0-0.5",
        "description": (
            "Combination of variance and mean of the red-green and yellow-blue axes."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "channel_cast": {
        "label": "Channel cast",
        "unit": "maximum difference between channel means [0,1]",
        "description": (
            "Global colour imbalance. High = strong cast or bad white balance."
        ),
        "aggregation": "median",
        "measured_on": ANALYSIS,
    },
    "instability": {
        "label": "Internal instability",
        "unit": "mean combined distance per sample pair",
        "description": (
            "Change within the shot: motion, flicker or exposure noise."
        ),
        "aggregation": "mean of pairwise distances",
        "measured_on": "samples at analysis_fps",
    },
    "motion_per_second": {
        "label": "Change per second",
        "unit": "combined distance / s",
        "description": (
            "Rate of visual change. Scales with ``analysis_fps`` to stay comparable."
        ),
        "aggregation": "mean of pairwise distances / dt",
        "measured_on": "samples at analysis_fps",
    },
    "translation_consistency": {
        "label": "Translation coherence",
        "unit": "vector coherence [0,1]",
        "description": (
            "1 = motion in a single direction (clean pan); "
            "0 = random direction (unstable tripod)."
        ),
        "aggregation": "vector coherence |sum(v)| / sum(|v|)",
        "measured_on": "motion thumbnail, longest side 96 px",
    },
    "jitter_px": {
        "label": "Jitter",
        "unit": "px per sample pair",
        "description": (
            "Deviation of translation acceleration. Proxy for hand shake."
        ),
        "aggregation": "std of translation deltas",
        "measured_on": "motion thumbnail, longest side 96 px",
    },
    "pan_speed_px_s": {
        "label": "Pan speed",
        "unit": "px/s in the motion thumbnail",
        "description": "Median translation magnitude per second.",
        "aggregation": "median magnitude / dt",
        "measured_on": "motion thumbnail, longest side 96 px",
    },
    "phase_response": {
        "label": "Phase confidence",
        "unit": "phaseCorrelate response [0,1]",
        "description": (
            "Reliability of the translation estimate. Low on shots without texture."
        ),
        "aggregation": "median",
        "measured_on": "motion thumbnail",
    },
    "duration_seconds": {
        "label": "Shot duration",
        "unit": "seconds",
        "description": (
            "Duration measured between the first and last sample of the shot."
        ),
        "aggregation": "end - start",
        "measured_on": "sample timestamps",
    },
    "clip_total": {
        "label": "Total clipping",
        "unit": "fraction of pixels [0,1]",
        "description": "``black_clip + white_clip``, capped at 1.",
        "aggregation": "derived",
        "measured_on": ANALYSIS,
    },
    "midtone_dev": {
        "label": "Midtone deviation",
        "unit": "[0,1], 0 = centred at 0.5",
        "description": (
            "``2 * |mean - 0.5|``. Penalises underexposed or overexposed shots."
        ),
        "aggregation": "derived",
        "measured_on": ANALYSIS,
    },
    "dynamic_range": {
        "label": "Useful dynamic range",
        "unit": "luminance [0,1]",
        "description": (
            "``p95 - p05``. Contrast without contamination from extreme outliers."
        ),
        "aggregation": "derived",
        "measured_on": ANALYSIS,
    },
}

DIMENSIONS: dict[str, dict[str, Any]] = {
    "sharpness": {
        "label": "Sharpness",
        "description": (
            "Real focus: high-frequency energy measured on the Y plane."
        ),
        "components": [
            {
                "id": "vol",
                "metric": "variance_laplacian",
                "weight": 0.5,
                "mode": "higher_better",
                "transform": "log1p",
                "range_key": "variance_laplacian",
            },
            {
                "id": "ten",
                "metric": "tenengrad",
                "weight": 0.5,
                "mode": "higher_better",
                "transform": "log1p",
                "range_key": "tenengrad",
            },
        ],
        "fallback_components": [],
    },
    "exposure": {
        "label": "Exposure",
        "description": (
            "Unrecoverable clipping and midtone centring. "
            "Absolute formula, not percentile."
        ),
        "components": [
            {
                "id": "clip",
                "metric": "clip_total",
                "weight": 0.5,
                "mode": "lower_better",
                "transform": "identity",
                "range_key": "clip_total",
                "force_absolute": True,
            },
            {
                "id": "midtone",
                "metric": "midtone_dev",
                "weight": 0.5,
                "mode": "lower_better",
                "transform": "identity",
                "range_key": "midtone_dev",
                "force_absolute": True,
            },
        ],
        "fallback_components": [],
    },
    "contrast": {
        "label": "Contrast",
        "description": (
            "Global deviation and useful range. Avoids washed-out or harsh shots without detail."
        ),
        "components": [
            {
                "id": "std",
                "metric": "std",
                "weight": 0.7,
                "mode": "higher_better",
                "transform": "identity",
                "range_key": "luminance_std",
            },
            {
                "id": "range",
                "metric": "dynamic_range",
                "weight": 0.3,
                "mode": "higher_better",
                "transform": "identity",
                "range_key": "dynamic_range",
            },
        ],
        "fallback_components": [],
    },
    "stability": {
        "label": "Stability",
        "description": (
            "Clean pan versus shake. Uses phase translation; when unreliable, "
            "falls back to instability and records it."
        ),
        "components": [
            {
                "id": "coherence",
                "metric": "translation_consistency",
                "weight": 0.6,
                "mode": "higher_better",
                "transform": "identity",
                "range_key": "translation_consistency",
            },
            {
                "id": "jitter",
                "metric": "jitter_px",
                "weight": 0.4,
                "mode": "lower_better",
                "transform": "identity",
                "range_key": "jitter_px",
            },
        ],
        "fallback_components": [
            {
                "id": "instability",
                "metric": "instability",
                "weight": 1.0,
                "mode": "lower_better",
                "transform": "identity",
                "range_key": "instability",
            },
        ],
    },
    "motion": {
        "label": "Motion",
        "description": (
            "Amount of motion against a target band: "
            "neither a dead shot nor chaos."
        ),
        "components": [
            {
                "id": "pan",
                "metric": "pan_speed_px_s",
                "weight": 0.5,
                "mode": "band",
                "transform": "identity",
                "band_key": "pan_speed_px_s",
            },
            {
                "id": "change",
                "metric": "motion_per_second",
                "weight": 0.5,
                "mode": "band",
                "transform": "identity",
                "band_key": "motion_per_second",
            },
        ],
        "fallback_components": [],
    },
    "color": {
        "label": "Color",
        "description": (
            "Chroma richness, reasonable saturation and absence of a colour cast."
        ),
        "components": [
            {
                "id": "colorfulness",
                "metric": "colorfulness",
                "weight": 0.45,
                "mode": "higher_better",
                "transform": "identity",
                "range_key": "colorfulness",
            },
            {
                "id": "saturation",
                "metric": "saturation_mean",
                "weight": 0.35,
                "mode": "band",
                "transform": "identity",
                "band_key": "saturation_mean",
            },
            {
                "id": "cast",
                "metric": "channel_cast",
                "weight": 0.20,
                "mode": "lower_better",
                "transform": "identity",
                "range_key": "channel_cast",
            },
        ],
        "fallback_components": [],
    },
    "texture": {
        "label": "Texture",
        "description": (
            "Tonal richness and micro-contrast. Rewards images with information, "
            "not empty shots."
        ),
        "components": [
            {
                "id": "entropy",
                "metric": "entropy",
                "weight": 0.5,
                "mode": "higher_better",
                "transform": "identity",
                "range_key": "entropy",
            },
            {
                "id": "local",
                "metric": "local_contrast",
                "weight": 0.5,
                "mode": "higher_better",
                "transform": "identity",
                "range_key": "local_contrast",
            },
        ],
        "fallback_components": [],
    },
    "duration": {
        "label": "Duration",
        "description": (
            "Shot duration against a preset target band."
        ),
        "components": [
            {
                "id": "duration",
                "metric": "duration_seconds",
                "weight": 1.0,
                "mode": "band",
                "transform": "identity",
                "band_key": "duration_seconds",
            },
        ],
        "fallback_components": [],
    },
}


def dimension_components(dimension: str, fallback: bool = False) -> list[dict[str, Any]]:
    """Return the component list for a dimension, optionally its fallback list."""
    key = "fallback_components" if fallback else "components"
    return list(DIMENSIONS[dimension][key])


def metric_label(metric: str) -> str:
    return FIELD_CATALOG.get(metric, {}).get("label", metric)


def field_catalog() -> dict[str, dict[str, Any]]:
    """Return a shallow copy suitable for embedding in the UI document."""
    return {key: dict(value) for key, value in FIELD_CATALOG.items()}


def dimension_catalog() -> dict[str, dict[str, Any]]:
    """Return the dimension definitions, components included, for the UI document."""
    return {
        key: {
            "label": value["label"],
            "description": value["description"],
            "components": [dict(component) for component in value["components"]],
            "fallback_components": [
                dict(component) for component in value["fallback_components"]
            ],
        }
        for key, value in DIMENSIONS.items()
    }
