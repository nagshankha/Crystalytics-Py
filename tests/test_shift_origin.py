import numpy as np
import pytest

from crystalytics_py.crystal_structure import CrystalStructure


def _skew_supercell(sc):
    """
    Construct an index-two simple-cubic superlattice with skewed
    bounding vectors.
    """
    return sc.get_superlattice_crystal_structure(
        np.array(
            [
                [2.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    )


def test_shift_origin_default_preserves_existing_behavior(sc):
    """
    Omitting shift_origin, explicitly passing None, and requesting
    no shifted axes must produce identical replication outputs.
    """
    original = sc.replicate(
        repetitions=[2, 2, 1],
    )

    explicit_none = sc.replicate(
        repetitions=[2, 2, 1],
        shift_origin=None,
    )

    all_false = sc.replicate(
        repetitions=[2, 2, 1],
        shift_origin=(False, False, False),
    )

    assert len(original) == 3

    for expected, actual in zip(original, explicit_none):
        np.testing.assert_array_equal(actual, expected)

    for expected, actual in zip(original, all_false):
        np.testing.assert_array_equal(actual, expected)


def test_shift_origin_centers_only_selected_orthogonal_axes(sc):
    """
    An orthogonal 2x2x1 cell should be centered along x and z
    without changing the atomic coordinates along y.
    """
    positions, atom_types, cell = sc.replicate(
        repetitions=[2, 2, 1],
        shift_origin=(True, False, True),
    )

    expected_positions = np.array(
        [
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [1.5, 0.0, 0.5],
            [1.5, 1.0, 0.5],
        ]
    )

    np.testing.assert_allclose(
        positions,
        expected_positions,
    )

    np.testing.assert_allclose(
        cell,
        np.diag([2.0, 2.0, 1.0]),
    )

    assert len(atom_types) == 4


def test_shift_origin_centers_skew_partial_cell(sc):
    """
    A skewed, partially replicated cell must be centered using
    distances perpendicular to its faces, not Cartesian extents.

    For the selected geometry, the correct Cartesian displacement
    is [0.5, 0.5, 0.5].
    """
    crystal = _skew_supercell(sc)

    original_positions, original_types, original_cell = (
        crystal.replicate(
            repetitions=[1, 1, 1],
            partial_plane_steps=[1, 0, 0],
        )
    )

    positions, atom_types, cell = crystal.replicate(
        repetitions=[1, 1, 1],
        partial_plane_steps=[1, 0, 0],
        shift_origin=(True, True, True),
    )

    expected_cell = np.array(
        [
            [3.0, 1.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    expected_displacement = np.array(
        [0.5, 0.5, 0.5]
    )

    np.testing.assert_allclose(
        cell,
        expected_cell,
    )

    np.testing.assert_allclose(
        cell,
        original_cell,
    )

    np.testing.assert_allclose(
        positions,
        original_positions + expected_displacement,
    )

    np.testing.assert_array_equal(
        atom_types,
        original_types,
    )

    # Independently check centering in the coordinates
    # perpendicular to the three pairs of cell faces.
    face_coordinates = np.linalg.solve(
        cell.T,
        positions.T,
    ).T

    np.testing.assert_allclose(
        face_coordinates.min(axis=0)
        + face_coordinates.max(axis=0),
        np.ones(3),
        atol=1e-12,
    )

    assert np.all(face_coordinates >= -1e-12)
    assert np.all(face_coordinates < 1.0 + 1e-12)


def test_shift_origin_skew_cell_respects_axis_mask(sc):
    """
    Centering along only the first skew-cell direction must
    leave the other two face-normal coordinates unchanged.

    This distinguishes crystallographic centering from
    independent Cartesian x/y/z centering.
    """
    crystal = _skew_supercell(sc)

    original_positions, _, cell = crystal.replicate(
        repetitions=[1, 1, 1],
        partial_plane_steps=[1, 0, 0],
    )

    positions, _, shifted_cell = crystal.replicate(
        repetitions=[1, 1, 1],
        partial_plane_steps=[1, 0, 0],
        shift_origin=(True, False, False),
    )

    np.testing.assert_allclose(
        shifted_cell,
        cell,
    )

    # The first fractional shift is 1/6.
    # Cell vector 0 is [3, 1.5, 0].
    expected_displacement = np.array(
        [0.5, 0.25, 0.0]
    )

    np.testing.assert_allclose(
        positions,
        original_positions + expected_displacement,
    )

    original_fractional = np.linalg.solve(
        cell.T,
        original_positions.T,
    ).T

    shifted_fractional = np.linalg.solve(
        cell.T,
        positions.T,
    ).T

    np.testing.assert_allclose(
        shifted_fractional[:, 1:],
        original_fractional[:, 1:],
        atol=1e-12,
    )


def test_shift_origin_preserves_motif_provenance(sc):
    """
    Shifting must preserve the order and identity of all generated
    atomic sites, including after partial-cell filtering.
    """
    crystal = sc.get_superlattice_crystal_structure(
        np.array(
            [
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    )

    original = crystal.replicate(
        repetitions=[1, 1, 1],
        partial_plane_steps=[1, 0, 0],
        return_motif_indices=True,
    )

    shifted = crystal.replicate(
        repetitions=[1, 1, 1],
        partial_plane_steps=[1, 0, 0],
        return_motif_indices=True,
        shift_origin=(True, True, True),
    )

    original_positions, original_types, original_cell, original_indices = (
        original
    )

    positions, atom_types, cell, motif_indices = shifted

    assert len(positions) == 3

    assert (
        len(positions)
        == len(atom_types)
        == len(motif_indices)
    )

    np.testing.assert_array_equal(
        atom_types,
        original_types,
    )

    np.testing.assert_array_equal(
        motif_indices,
        original_indices,
    )

    np.testing.assert_allclose(
        cell,
        original_cell,
    )

    # Every atom must undergo precisely the same translation.
    displacements = positions - original_positions

    np.testing.assert_allclose(
        displacements,
        np.broadcast_to(
            displacements[0],
            displacements.shape,
        ),
        atol=1e-12,
    )


def test_shift_origin_centers_single_atom_partial_cell(sc):
    """
    A partial cell containing one atom must place that atom at
    the geometric center when all directions are selected.
    """
    crystal = _skew_supercell(sc)

    positions, atom_types, cell = crystal.replicate(
        repetitions=[0, 1, 1],
        partial_plane_steps=[1, 0, 0],
        shift_origin=(True, True, True),
    )

    assert len(positions) == 1
    assert len(atom_types) == 1

    expected_position = 0.5 * np.sum(
        cell,
        axis=0,
    )

    np.testing.assert_allclose(
        positions[0],
        expected_position,
        atol=1e-12,
    )


def test_shift_origin_supports_two_dimensional_crystals():
    """
    The centering mask must adapt to the crystal dimension,
    rather than assuming three dimensions.
    """
    crystal = CrystalStructure(
        np.eye(2, dtype=float)
    )

    positions, atom_types, cell = crystal.replicate(
        repetitions=[2, 1],
        shift_origin=(True, True),
    )

    expected_positions = np.array(
        [
            [0.5, 0.5],
            [1.5, 0.5],
        ]
    )

    np.testing.assert_allclose(
        positions,
        expected_positions,
    )

    np.testing.assert_allclose(
        cell,
        np.diag([2.0, 1.0]),
    )

    assert len(atom_types) == 2


@pytest.mark.parametrize(
    "invalid_shift_origin",
    [
        True,
        [True, False],
        [True, False, True, False],
        [1, 0, 1],
        [True, 1, False],
        ["True", "False", "True"],
    ],
)
def test_shift_origin_rejects_invalid_masks(
    sc,
    invalid_shift_origin,
):
    """
    shift_origin must be None or an explicitly Boolean sequence
    containing exactly one entry per spatial dimension.
    """
    with pytest.raises(
        ValueError,
        match="shift_origin",
    ):
        sc.replicate(
            repetitions=[2, 2, 2],
            shift_origin=invalid_shift_origin,
        )