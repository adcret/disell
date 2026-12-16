"""Reproducibility tests for the optional ``random_seed`` parameter.

When ``random_seed`` is a non-negative integer the internal ``std::mt19937``
RNG is seeded deterministically, so repeated calls with identical inputs must
produce identical segmentations. When ``random_seed`` is None the behaviour
falls back to ``std::random_device`` (non-reproducible) but must still return a
valid segmentation array.
"""

import numpy as np
import pytest

from disell.cell_identification import flood_fill_dfxm, flood_fill_dfxm_two_stage


def _make_inputs():
    # Small structured-but-noisy 2D property map so the segmentation depends on
    # the random seed order (and is therefore a meaningful reproducibility test).
    rng = np.random.default_rng(0)
    H, W = 16, 16
    prop = rng.random((H, W, 1)).astype(np.float32)
    # Keep a 1-voxel masked-off frame, which is the realistic usage pattern.
    mask = np.zeros((H, W), dtype=bool)
    mask[1:-1, 1:-1] = True
    footprint = np.ones((3, 3), dtype=bool)
    return prop, footprint, mask


def _is_valid_segmentation(seg, shape):
    return (
        isinstance(seg, np.ndarray)
        and seg.shape == shape
        and np.issubdtype(seg.dtype, np.integer)
    )


def test_flood_fill_dfxm_reproducible():
    prop, footprint, mask = _make_inputs()
    kwargs = dict(
        footprint=footprint,
        local_threshold=0.2,
        footprint_tolerance=0.5,
        mask=mask,
        max_iterations=200,
        min_grain_size=2,
        stagnation_tolerance=0,
    )

    result1 = flood_fill_dfxm(prop, random_seed=42, **kwargs)
    result2 = flood_fill_dfxm(prop, random_seed=42, **kwargs)

    assert np.array_equal(result1["segmentation"], result2["segmentation"])

    # random_seed=None must still run and return a valid segmentation array.
    result_none = flood_fill_dfxm(prop, random_seed=None, **kwargs)
    assert _is_valid_segmentation(result_none["segmentation"], prop.shape[:2])


def test_flood_fill_dfxm_two_stage_reproducible():
    prop, footprint, mask = _make_inputs()
    kwargs = dict(
        footprint=footprint,
        local_misorientation_threshold=0.2,
        footprint_tolerance=0.5,
        mask=mask,
        max_iterations=200,
        min_grain_size=2,
        stagnation_tolerance=0,
    )

    result1, sizes_initial1 = flood_fill_dfxm_two_stage(prop, random_seed=42, **kwargs)
    result2, sizes_initial2 = flood_fill_dfxm_two_stage(prop, random_seed=42, **kwargs)

    assert np.array_equal(sizes_initial1, sizes_initial2)
    assert np.array_equal(result1["segmentation"], result2["segmentation"])

    # random_seed=None must still run and return a valid segmentation array.
    result_none, _ = flood_fill_dfxm_two_stage(prop, random_seed=None, **kwargs)
    assert _is_valid_segmentation(result_none["segmentation"], prop.shape[:2])


@pytest.mark.parametrize(
    "seeds, fill_remaining, capped",
    [
        ([0], False, False),  # list exhausted
        ([1, 0], False, False),  # remaining seed already claimed
        ([2, 0], False, True),  # another usable seed
        ([0], True, True),  # random draws still allowed
    ],
)
def test_final_growth_cap_requires_another_usable_seed(seeds, fill_remaining, capped):
    from disell import flood_fill_random_seeds_3d

    field = np.array([0, 0, 1], dtype=np.float32).reshape(1, 1, 3, 1)
    result = flood_fill_random_seeds_3d(
        field,
        np.ones((1, 1, 3), dtype=bool),
        local_threshold=0.1,
        footprint_tolerance=0.0,
        mask=np.ones(field.shape[:-1], dtype=np.uint8),
        max_iterations=1,
        min_grain_size=1,
        fill_remaining=fill_remaining,
        stagnation_tolerance=0,
        seed_points=np.array([[0, 0, x] for x in seeds]),
    )
    np.testing.assert_array_equal(result["segmentation"].ravel(), [1, 1, 0])
    assert result["remaining_voxels"] == 1
    assert result["max_iterations_reached"] is capped


def test_two_stage_cap_warns_only_for_incomplete_collection():
    field = np.array([0, 0, 1, 1], dtype=np.float32).reshape(1, 4, 1)
    kwargs = dict(
        footprint=np.ones((1, 3), dtype=bool),
        local_misorientation_threshold=0.1,
        footprint_tolerance=0.0,
        min_grain_size=2,
        random_seed=0,
    )
    with pytest.warns(RuntimeWarning, match="max_iterations=1"):
        limited, _ = flood_fill_dfxm_two_stage(field, max_iterations=1, **kwargs)
    diagnostics = limited["diagnostics"]
    assert diagnostics["candidate_collection"]["max_iterations_reached"]
    assert not diagnostics["final_growth"]["max_iterations_reached"]

    full, _ = flood_fill_dfxm_two_stage(field, **kwargs)
    assert full["diagnostics"]["candidate_collection"]["remaining_voxels"] == 0
    assert sorted(full["sizes"]) == [2, 2]
