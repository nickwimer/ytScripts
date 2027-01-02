"""Tests for the slice, average, line, isosurface and threshold extraction helpers
and the plots of what they extract."""

import h5py
import matplotlib
import numpy as np
import pandas as pd
import pytest
import yt
from skimage.measure import marching_cubes

import data_extraction.extract_averages as averages
import data_extraction.extract_isosurfaces as iso
import data_extraction.extract_lines as lines
import data_extraction.extract_slices as extract_slices
import data_extraction.extract_threshold as threshold
import plot_data.plot_slices as plot_slices
import plot_data.plot_threshold as plot_threshold
import ytscripts.utilities as utils

# Every script needs --datapath; the parser only checks that it is set
DATA = ["--datapath", "."]


def test_lines_with_different_cells_line_up_by_position():
    """With AMR the cells along the line change between times."""
    coarse = (np.array([0.75, 0.25]), np.array([30.0, 10.0]), {})
    refined = (np.array([0.125, 0.375, 0.75]), np.array([1.0, 2.0, 3.0]), {})
    df = lines.lines_to_dataframe({2.0: refined, 1.0: coarse}, "x")

    assert list(df.columns) == [1.0, 2.0]
    assert list(df.index) == [0.125, 0.25, 0.375, 0.75]
    assert df.index.name == "x"
    assert df.loc[0.25, 1.0] == 10.0
    assert df.loc[0.75, 1.0] == 30.0
    assert df.loc[0.75, 2.0] == 3.0
    assert np.isnan(df.loc[0.25, 2.0])


def test_line_args_need_field_and_two_coords():
    parser = lines.get_parser()
    with pytest.raises(SystemExit):
        lines.get_args(parser, [*DATA, "--coords", "0", "0"])
    with pytest.raises(SystemExit):
        lines.get_args(parser, [*DATA, "--field", "temp", "--coords", "0"])

    args = lines.get_args(
        parser, [*DATA, "--field", "temp", "--coords", "0", "-1", "--normal", "x"]
    )
    assert args["coords"] == [0.0, -1.0]
    assert args["normal"] == "x"


def test_diagonal_line_args_need_a_point(capsys):
    parser = lines.get_parser()
    with pytest.raises(SystemExit):
        lines.get_args(
            parser, [*DATA, "--field", "temp", "--coords", "0", "1", "--normal", "xz"]
        )
    assert "--coords needs three values" in capsys.readouterr().err

    args = lines.get_args(
        lines.get_parser(),
        [*DATA, "--field", "temp", "--coords", "0", "1", "2", "--normal", "x-z"],
    )
    assert args["coords"] == [0.0, 1.0, 2.0]
    assert args["normal"] == "x-z"


def test_line_coords_from_input_file_must_be_two_values(tmp_path):
    ifile = tmp_path / "line.toml"
    ifile.write_text('field = "temp"\ncoords = [0.0, 1.0, 2.0]\n')
    with pytest.raises(SystemExit):
        lines.get_args(lines.get_parser(), ["--ifile", str(ifile)])


def test_extra_fields_sampled_at_vertices():
    spacing = (0.5, 0.25, 2.0)
    i, j, k = np.meshgrid(np.arange(12), np.arange(10), np.arange(8), indexing="ij")
    x, y, z = i * spacing[0], j * spacing[1], k * spacing[2]
    sphere = (x - 3) ** 2 + (y - 1.2) ** 2 + (z - 7) ** 2
    linear = 2 * x - y + 0.5 * z

    verts, _, _, _ = marching_cubes(sphere, level=4.0, spacing=spacing)

    # marching_cubes returns float32 vertices, so compare at that precision.
    # The isosurface field itself comes back as the iso value at every vertex.
    np.testing.assert_allclose(
        iso.sample_at_vertices(sphere, verts, spacing), 4.0, rtol=1e-5
    )
    # A linear field is reproduced exactly at the vertex positions
    expected = 2 * verts[:, 0] - verts[:, 1] + 0.5 * verts[:, 2]
    np.testing.assert_allclose(
        iso.sample_at_vertices(linear, verts, spacing), expected, rtol=1e-5
    )


def test_ghost_padding_stays_inside_the_domain():
    level_dims = [16, 16, 16]
    # Interior grid: one ghost layer on every side
    low, high = iso.ghost_padding([4, 4, 4], [8, 8, 8], level_dims, 1)
    assert list(low) == [1, 1, 1] and list(high) == [1, 1, 1]

    # Touching the low and high domain edges: no ghost cells past them
    low, high = iso.ghost_padding([0, 4, 8], [8, 8, 8], level_dims, 1)
    assert list(low) == [0, 1, 1] and list(high) == [1, 1, 0]

    # One cell in from either edge: the ghost layer still fits (this was skipped)
    low, high = iso.ghost_padding([1, 4, 4], [8, 8, 11], level_dims, 1)
    assert list(low) == [1, 1, 1] and list(high) == [1, 1, 1]


def test_extra_fields_need_hdf5_or_xdmf_output(capsys):
    parser = iso.get_parser()
    with pytest.raises(SystemExit):
        iso.get_args(parser, [*DATA, "--value", "1", "--extra_fields", "rho"])
    assert "--extra_fields needs --format hdf5 or xdmf" in capsys.readouterr().err

    args = iso.get_args(
        iso.get_parser(),
        [*DATA, "--value", "1", "--format", "xdmf", "--extra_fields", "rho", "temp"],
    )
    assert args["extra_fields"] == ["rho", "temp"]


# Each axis of the test domain has its own length
BBOX = {"x": (0.0, 1.0), "y": (0.0, 2.0), "z": (0.0, 3.0)}
DIMS = {"x": 4, "y": 6, "z": 8}
R = np.sqrt(0.5)


@pytest.fixture(scope="module")
def position_ds():
    """Return a uniform grid whose fields pos_x, pos_y and pos_z hold the position."""
    centers = [
        lo + (np.arange(DIMS[axis]) + 0.5) * (hi - lo) / DIMS[axis]
        for axis, (lo, hi) in BBOX.items()
    ]
    data = {
        f"pos_{axis}": (pos, "")
        for axis, pos in zip("xyz", np.meshgrid(*centers, indexing="ij"))
    }
    data["unity"] = (np.ones(tuple(DIMS.values())), "")
    return yt.load_uniform_grid(
        data,
        tuple(DIMS.values()),
        length_unit="cm",
        bbox=np.array(list(BBOX.values())),
    )


def test_line_ends_clip_to_the_box():
    start, end = lines.line_ends((0, 0, 0), (1, 2, 3), (R, 0, R), (0.5, 1.0, 1.5))
    np.testing.assert_allclose(start, (0, 1, 1), atol=1e-12)
    np.testing.assert_allclose(end, (1, 1, 2), atol=1e-12)

    with pytest.raises(ValueError, match="misses the domain"):
        lines.line_ends((0, 0, 0), (1, 2, 3), (R, 0, R), (0.5, 5.0, 1.5))
    with pytest.raises(ValueError, match="misses the domain"):
        lines.line_ends((0, 0, 0), (1, 2, 3), (R, 0, -R), (5.0, 1.0, 5.0))


def test_diagonal_line_positions_are_distances_along_it(position_ds):
    positions, ray = lines.take_line(position_ds, "xz", [0.5, 1.0, 1.5])
    positions = np.asarray(positions)
    # From (0, 1, 1) to (1, 1, 2): (x + z)/sqrt(2) runs from 1/sqrt(2) to 3/sqrt(2)
    assert positions.min() > R and positions.max() < 3 * R
    # Each cell holds the line where it passes: x and z rise along it, y stays
    order = np.argsort(positions)
    for axis in "xz":
        assert np.all(np.diff(np.asarray(ray[f"pos_{axis}"])[order]) >= 0)
    np.testing.assert_allclose(ray["pos_y"], 7 / 6)
    np.testing.assert_allclose(
        positions,
        R * (np.asarray(ray["pos_x"]) + np.asarray(ray["pos_z"])),
        atol=np.hypot(0.125, 0.1875) + 1e-9,
    )


def test_axis_line_is_unchanged(position_ds):
    positions, ray = lines.take_line(position_ds, "x", [1.0, 1.5])
    np.testing.assert_allclose(positions, [0.125, 0.375, 0.625, 0.875])
    np.testing.assert_allclose(ray["pos_x"], positions)


def test_diagonal_slice_extraction(position_ds):
    normal, across, up = utils.slice_basis("xz")
    attributes = utils.get_attributes(position_ds)
    _, frb, plane = extract_slices.cut_plane(
        position_ds, attributes, normal, across, up, 1.0
    )
    assert plane["center"] @ normal == pytest.approx(1.0)
    # On x + z = sqrt(2), x runs from 0 to 1, so (x - z)/sqrt(2) = sqrt(2) x - 1
    np.testing.assert_allclose(plane["bounds"], (-1, np.sqrt(2) - 1, 0, 2))

    pos = {axis: np.asarray(frb[f"pos_{axis}"]) for axis in "xyz"}
    assert all(np.isfinite(image).all() for image in pos.values())
    # Rows run up (y), columns across ((x - z)/sqrt(2)), all on x + z = sqrt(2)
    assert np.all(np.diff(pos["y"], axis=0) >= 0) and pos["y"][-1, 0] > pos["y"][0, 0]
    np.testing.assert_allclose(np.diff(pos["y"], axis=1), 0)
    assert np.all(np.diff(pos["x"] - pos["z"], axis=1) >= 0)
    np.testing.assert_allclose(R * (pos["x"] + pos["z"]), 1.0, atol=0.3)

    with pytest.raises(ValueError, match="misses the domain"):
        extract_slices.cut_plane(position_ds, attributes, normal, across, up, 3.0)


def test_diagonal_slice_average(position_ds):
    data = position_ds.all_data()
    plane = averages.slice_data(position_ds, data, "xz", 2.0 * R)
    weight = averages.average_weight(position_ds, "xz", 2.0 * R)
    assert float(plane.mean("unity", weight=weight)) == pytest.approx(1.0)
    # x + z is 2 on the plane, and y covers its whole range
    assert float(plane.mean("pos_y", weight=weight)) == pytest.approx(1.0)
    x_plus_z = float(plane.mean("pos_x", weight=weight)) + float(
        plane.mean("pos_z", weight=weight)
    )
    assert x_plus_z == pytest.approx(2.0)

    # An axis normal is a plain slice
    plane = averages.slice_data(position_ds, data, "x", 0.6)
    np.testing.assert_allclose(plane["pos_x"], 0.625)


class SeriesNotRead(list):
    """A dataset series whose plotfiles must not be looped over."""

    def piter(self, *args, **kwargs):
        raise AssertionError("the plotfiles were read before the slice was checked")


@pytest.mark.parametrize(
    "span, message",
    [
        (["--min", "0.5", "--max", "3.0"], "misses"),
        (["--min", "0", "--max", "1"], "only touches"),
    ],
)
def test_slice_distances_are_checked_first(
    position_ds, tmp_path, monkeypatch, capsys, span, message
):
    """x + z spans 0 to 4 on the test domain, so the distance spans 0 to 2.83."""
    monkeypatch.setattr(
        utils, "load_dataseries", lambda **kwargs: (SeriesNotRead([position_ds]), {})
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "extract_slices.py",
            *DATA,
            *("--field", "pos_y", "--normal", "xz", "--num_slices", "3"),
            *span,
            *("--outpath", str(tmp_path)),
        ],
    )
    with pytest.raises(SystemExit):
        extract_slices.main()
    err = capsys.readouterr().err
    assert "--min/--max" in err and message in err
    assert not list(tmp_path.iterdir())


def test_average_location_is_checked_first(position_ds, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        utils, "load_dataseries", lambda **kwargs: (SeriesNotRead([position_ds]), {})
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "extract_averages.py",
            *DATA,
            *("--fields", "pos_x", "--normal", "xz", "--location", "5"),
            *("--outpath", str(tmp_path)),
        ],
    )
    with pytest.raises(SystemExit):
        averages.main()
    err = capsys.readouterr().err
    assert "--location" in err and "misses the domain" in err


def test_plot_a_diagonal_slice(position_ds, tmp_path, monkeypatch):
    normal, across, up = utils.slice_basis("xz")
    attributes = utils.get_attributes(position_ds)
    _, frb, plane = extract_slices.cut_plane(
        position_ds, attributes, normal, across, up, 2.0 * R
    )
    plane["labels"] = np.array(
        [utils.direction_label(across), utils.direction_label(up)]
    )
    datapath = tmp_path / "slices"
    datapath.mkdir()
    np.savez(
        datapath / "pos_y_xz1.4142_0.npz",
        fcoords=np.zeros((1, 3)),
        normal="xz",
        iloc=2.0 * R,
        fields="pos_y",
        slices={"pos_y": frb["pos_y"]},
        ds_attributes=attributes,
        **plane,
    )

    data = np.load(datapath / "pos_y_xz1.4142_0.npz", allow_pickle=True)
    ylen, xlen = data["slices"][()]["pos_y"].shape
    h, v, hlabel, vlabel, dh, dv, where = plot_slices.image_layout(data, xlen, ylen)
    # On x + z = 2, (x - z)/sqrt(2) runs from -sqrt(2) to 0 and y from 0 to 2
    np.testing.assert_allclose([h[0] - dh / 2, h[-1] + dh / 2], [-2 * R, 0], atol=1e-12)
    np.testing.assert_allclose([v[0] - dv / 2, v[-1] + dv / 2], [0, 2])
    assert (hlabel, vlabel, where) == (r"$(x - z)/\sqrt{2}$", "$y$", "xz: d")

    matplotlib.use("Agg")
    outpath = tmp_path / "images"
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_slices.py",
            "--datapath",
            str(datapath),
            "--outpath",
            str(outpath),
            "--field",
            "pos_y",
        ],
    )
    plot_slices.main()
    assert (outpath / "pos_y_xz1.4142_0.png").exists()


def write_plotfile(folder, fields, right_edge):
    """Write an AMReX plotfile of one grid, from fields of shape (nx, ny, nz)."""
    dims = next(iter(fields.values())).shape
    box = "((0,0,0) ({},{},{}) (0,0,0))".format(*(n - 1 for n in dims))
    widths = [edge / n for edge, n in zip(right_edge, dims)]
    header = [
        *("HyperCLaw-V1.1", len(fields), *fields),
        # Dimensions, time, finest level and the domain
        *(3, 0.5, 0, "0 0 0", "{} {} {}".format(*right_edge), "", box),
        # Step, cell widths, coordinates and boundary, then the grids of level 0
        *(0, "{} {} {}".format(*widths), 0, 0, "0 1 0.5", 0),
        *(f"0 {edge}" for edge in right_edge),
        *("Level_0/Cell", ""),
    ]
    cells = [1, 1, len(fields), 0, "(1 0", box, ")", 1, "FabOnDisk: Cell_D_00000 0", ""]
    real = "((8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1)))"
    data = np.stack(list(fields.values()), axis=-1).astype("<f8")

    level = folder / "Level_0"
    level.mkdir(parents=True)
    (folder / "Header").write_text("\n".join(map(str, header)))
    (level / "Cell_H").write_text("\n".join(map(str, cells)))
    (level / "Cell_D_00000").write_bytes(
        f"FAB {real}{box} {len(fields)}\n".encode() + data.tobytes(order="F")
    )


@pytest.fixture(scope="module")
def si_plotfile(tmp_path_factory):
    """Write a plotfile in SI units, as PeleLMeX does: kg/m**3 and m/s in a box in m.

    Returns the folder it is in, its fields and the positions of its cells.
    """
    edges, dims = (0.1, 0.2, 0.3), (8, 10, 12)
    centers = [(np.arange(n) + 0.5) * edge / n for edge, n in zip(edges, dims)]
    x, y, z = np.meshgrid(*centers, indexing="ij")
    fields = {
        "density": 1.2 - 3.0 * x + y - 0.5 * z,
        "temp": 300.0 + 1000.0 * x + 500.0 * y + 100.0 * z,
        "x_velocity": 0.5 - 2.0 * y,
        "y_velocity": 4.0 + 30.0 * x + 10.0 * y,
        "z_velocity": 1.0 + 5.0 * z,
    }
    folder = tmp_path_factory.mktemp("si")
    write_plotfile(folder / "plt00000", fields, edges)
    return folder, fields, centers


@pytest.fixture
def extract_si(si_plotfile, tmp_path_factory, monkeypatch):
    """Return a function that runs a script on si_plotfile and returns its output."""

    def run(script, *options):
        outpath = tmp_path_factory.mktemp("saved")
        paths = ("--datapath", str(si_plotfile[0]), "--outpath", str(outpath))
        monkeypatch.setattr("sys.argv", [script.__file__, *paths, *options])
        script.main()
        (saved,) = outpath.iterdir()
        return saved

    return run


def read_slice(path):
    """Return the values in a file saved by extract_slices."""
    (values,) = np.load(path, allow_pickle=True)["slices"][()].values()
    return values


@pytest.mark.parametrize("normal, location", [("z", "0.1375"), ("xz", "0.14")])
@pytest.mark.parametrize(
    "field, cgs_units, si_units",
    [
        (["density"], "g/cm**3", "kg/m**3"),
        (["y_velocity"], "cm/s", "m/s"),
        (["temp"], "dimensionless", "dimensionless"),
        # yt works these out from the fields in the plotfile
        (["velocity_magnitude"], "cm/s", "m/s"),
        (["kinetic_energy_density"], "dyn/cm**2", "Pa"),
        (["density", "--gradient", "x"], "g/cm**4", "kg/m**4"),
        (["temp", "--gradient", "magnitude"], "1/cm", "1/m"),
        (["y_velocity", "--gradient", "x"], "1/s", "1/s"),
    ],
)
def test_si_slices(extract_si, normal, location, field, cgs_units, si_units):
    """Without --SI yt takes the same numbers for cgs, so only the units may differ."""
    where = ("--normal", normal, "--min", location, "--max", location)
    options = ("--field", *field, *where, "--num_slices", "1")
    cgs = read_slice(extract_si(extract_slices, *options))
    si = read_slice(extract_si(extract_slices, *options, "--SI"))

    assert (str(cgs.units), str(si.units)) == (cgs_units, si_units)
    assert np.ptp(cgs) > 0
    np.testing.assert_allclose(si, cgs.d, rtol=1e-12)


def test_si_slices_hold_the_numbers_of_the_plotfile(si_plotfile, extract_si):
    _, fields, _ = si_plotfile
    # The sixth layer of cells along z
    where = ("--normal", "z", "--min", "0.1375", "--max", "0.1375", "--num_slices", "1")
    for name in ("density", "y_velocity"):
        saved = extract_si(extract_slices, "--SI", "--field", name, *where)
        expected = fields[name][:, :, 5].T
        np.testing.assert_allclose(read_slice(saved), expected, rtol=1e-12)

    # y_velocity rises by 30 m/s per m along x, away from the edges of the domain
    options = ("--SI", "--field", "y_velocity", "--gradient", "x")
    saved = extract_si(extract_slices, *options, *where)
    np.testing.assert_allclose(read_slice(saved)[:, 1:-1], 30.0)


@pytest.mark.parametrize(
    "normal, coords", [("y", ("0.1375", "0.04375")), ("xz", ("0", "0.07", "0.1"))]
)
@pytest.mark.parametrize(
    "field, cgs_units, si_units",
    [
        ("density", "g/cm**3", "kg/m**3"),
        ("y_velocity", "cm/s", "m/s"),
        ("temp", "dimensionless", "dimensionless"),
        ("kinetic_energy_density", "dyn/cm**2", "Pa"),
    ],
)
def test_si_lines(si_plotfile, extract_si, normal, coords, field, cgs_units, si_units):
    options = ("--field", field, "--normal", normal, "--coords", *coords)
    cgs = pd.read_pickle(extract_si(lines, *options))
    si = pd.read_pickle(extract_si(lines, *options, "--SI"))

    assert cgs.attrs["units"] == {"position": "cm", "field": cgs_units}
    assert si.attrs["units"] == {"position": "m", "field": si_units}
    np.testing.assert_allclose(si.index, cgs.index, rtol=1e-12)
    np.testing.assert_allclose(si, cgs, rtol=1e-12)

    _, fields, centers = si_plotfile
    if normal == "y" and field in fields:
        # Along y through the fourth cell in x and the sixth in z
        np.testing.assert_allclose(si.index, centers[1])
        np.testing.assert_allclose(si[0.5], fields[field][3, :, 5])


@pytest.mark.parametrize(
    "options, label",
    [
        (["density"], "density (g/cm**3)"),
        (["density", "--SI"], "density (kg/m**3)"),
        (["density", "--SI", "--gradient", "x"], "density_gradient_x (kg/m**4)"),
        (["temp", "--SI"], "temp"),
    ],
)
def test_plot_slices_labels_the_colorbar(
    extract_si, tmp_path, monkeypatch, options, label
):
    where = ("--normal", "z", "--min", "0.1375", "--max", "0.1375", "--num_slices", "1")
    saved = extract_si(extract_slices, "--field", *options, *where)

    matplotlib.use("Agg")
    figures = []
    monkeypatch.setattr(
        "matplotlib.figure.Figure.savefig", lambda fig, *_, **__: figures.append(fig)
    )
    paths = ("--datapath", str(saved.parent), "--outpath", str(tmp_path))
    # A small image with long tick labels leaves little room beside the colorbar
    view = ("--pbox", "0", "0", "0.1", "0.05", "--fbounds", "-20000", "20000")
    options = ("--field", label.split()[0], *view)
    monkeypatch.setattr("sys.argv", ["plot_slices.py", *paths, *options])
    plot_slices.main()

    (fig,) = figures
    fig.draw_without_rendering()
    colorbar_label = fig.axes[-1].yaxis.label
    assert colorbar_label.get_text() == label
    assert colorbar_label.get_window_extent().x1 <= fig.bbox.x1


def test_threshold_mask_keeps_finest_cells_inside_the_band():
    values = np.array([0.5, 2.0, 3.0, 5.0, 2.5])
    child_mask = np.array([True, True, False, True, True])
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    coords = (x, np.zeros(5), np.zeros(5))

    mask = threshold.threshold_mask(values, child_mask, 1.0)
    assert list(mask) == [False, True, False, True, True]

    mask = threshold.threshold_mask(values, child_mask, 1.0, vmax=4.0)
    assert list(mask) == [False, True, False, False, True]

    bounds = (0.5, -1.0, -1.0, 3.5, 1.0, 1.0)
    mask = threshold.threshold_mask(
        values, child_mask, 1.0, coords=coords, bounds=bounds
    )
    assert list(mask) == [False, True, False, True, False]


def test_threshold_value_follows_the_function():
    vfunction = (1.0, 10.0, 3.0, 30.0)
    assert threshold.threshold_value(vfunction, 0.0) == 10.0
    assert threshold.threshold_value(vfunction, 2.0) == pytest.approx(20.0)
    assert threshold.threshold_value(vfunction, 4.0) == 30.0


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--value", "1", "--max", "1"], "--max must be larger than --value"),
        (["--vfunction", "0", "1", "2"], "--vfunction needs four values"),
        (["--value", "1", "--bounds", "0", "0", "0", "1"], "--bounds needs six"),
        (
            ["--value", "1", "--bounds", "0", "0", "0", "1", "-1", "1"],
            "--bounds needs each low value below its high",
        ),
        (["--value", "1"], "--field"),
        (["--field", "temp"], "--value or --vfunction"),
    ],
)
def test_threshold_args_are_checked(capsys, extra, message):
    if "--field" not in extra and message != "--field":
        extra = ["--field", "temp", *extra]
    with pytest.raises(SystemExit):
        threshold.get_args(threshold.get_parser(), [*DATA, *extra])
    assert message in capsys.readouterr().err


@pytest.fixture(scope="module")
def amr_ds():
    """Return a two level dataset with heat = x + y + z on every level."""
    grids = []
    for level, left, right, n in [(0, 0.0, 1.0, 8), (1, 0.25, 0.75, 8)]:
        centers = left + (np.arange(n) + 0.5) * (right - left) / n
        x, y, z = np.meshgrid(centers, centers, centers, indexing="ij")
        grids.append(
            {
                "level": level,
                "left_edge": [left] * 3,
                "right_edge": [right] * 3,
                "dimensions": [n] * 3,
                "heat": (x + y + z, ""),
                "temp": (2.0 * x, ""),
            }
        )
    return yt.load_amr_grids(
        grids, [8, 8, 8], length_unit="cm", bbox=np.array([[0.0, 1.0]] * 3)
    )


@pytest.mark.parametrize("normal", ["x", "y", "z"])
def test_slice_average_counts_each_level_by_its_area(amr_ds, normal):
    """The fine grid covers a quarter of the plane, so the mean level there is 1/4."""
    plane = averages.slice_data(amr_ds, amr_ds.all_data(), normal, 0.4)
    level = ("index", "grid_level")
    weight = averages.average_weight(amr_ds, normal)
    assert float(plane.mean(level, weight=weight)) == pytest.approx(0.25)

    # Weighted by volume, the coarse cells would count twice as much as they should
    volume = averages.average_weight(amr_ds)
    assert float(plane.mean(level, weight=volume)) == pytest.approx(1 / 7)
    # which is right over the domain, where the fine grid fills 1/8 of the volume
    domain = amr_ds.all_data()
    assert float(domain.mean(level, weight=volume)) == pytest.approx(1 / 8)


@pytest.mark.parametrize("distance", [0.0, 0.03, 1 / 16, 0.2, 0.3])
@pytest.mark.parametrize("normal", ["xz", "x-z", "xy", "y-z"])
def test_diagonal_slice_average_counts_each_cell_by_its_cut(amr_ds, normal, distance):
    """Planes such as x + z = 1 - distance, or x - z = -distance for a signed normal.

    In x they are 1 - distance long, with 1/2 - distance of that in the fine grid, which
    also covers half of the third axis. The distances put the plane through the corners
    of all cells, of none, and of the fine cells only.
    """
    middle = 0.0 if "-" in normal else 1.0
    location = (middle - distance) * R
    plane = averages.slice_data(amr_ds, amr_ds.all_data(), normal, location)
    weight = averages.average_weight(amr_ds, normal, location)
    fine_share = 0.5 * (0.5 - distance) / (1.0 - distance)
    level = ("index", "grid_level")
    assert float(plane.mean(level, weight=weight)) == pytest.approx(fine_share)


def test_axis_slice_average_of_one_level_is_not_changed(position_ds):
    """Cells of one size have the same share of the area as of the volume."""
    plane = averages.slice_data(position_ds, position_ds.all_data(), "x", 0.6)
    weight = averages.average_weight(position_ds, "x")
    volume = averages.average_weight(position_ds)
    for field in ("pos_x", "pos_y", "pos_z"):
        assert float(plane.mean(field, weight=weight)) == pytest.approx(
            float(plane.mean(field, weight=volume)), rel=1e-12
        )


@pytest.mark.parametrize("normal", ["z", "xz"])
def test_slice_average_has_the_units_of_the_domain_average(normal):
    """The average of a density depends on the units of the weight.

    yt gives cell volumes in cm**3, and with --SI a code_length is 1 m. A weight in
    other units would change the average by some power of 100.
    """
    ds = yt.load_uniform_grid(
        {"rho": (np.full((4, 4, 4), 1.2), "code_mass/code_length**3")},
        (4, 4, 4),
        length_unit="m",
        mass_unit="kg",
    )
    domain = ds.all_data()
    expected = float(domain.mean("rho", weight=averages.average_weight(ds)))
    plane = averages.slice_data(ds, domain, normal, 0.6)
    weight = averages.average_weight(ds, normal, 0.6)
    assert float(plane.mean("rho", weight=weight)) == pytest.approx(expected)


@pytest.fixture
def run_averages(tmp_path, monkeypatch):
    """Return a function that runs extract_averages.py on ds and loads what it saves.

    The script reads AMReX plotfiles, whose fields yt calls ("boxlib", name), so the
    given fields, a function and units for each name, are added to ds under such names.
    """

    def run(ds, fields, options):
        monkeypatch.setattr(ds, "fluid_types", (*ds.fluid_types, "boxlib"))
        for name, (function, units) in fields.items():
            ds.add_field(
                ("boxlib", name),
                function=function,
                sampling_type="cell",
                units=units,
                force_override=True,
            )
        monkeypatch.setattr(
            utils, "load_dataseries", lambda **kwargs: (yt.DatasetSeries([ds]), {})
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "extract_averages.py",
                *DATA,
                *("--name", "averages", "--outpath", str(tmp_path)),
                *options,
            ],
        )
        averages.main()
        return pd.read_pickle(tmp_path / "averages.pkl")

    return run


@pytest.mark.parametrize(
    "options, fine_share",
    [
        ([], 1 / 8),
        (["--normal", "z", "--location", "0.4"], 1 / 4),
        (["--normal", "xz", "--location", str(0.9 * R)], 2 / 9),
        # Without x < 1/4, which is all coarse
        (["--rm_eb"], 1 / 6),
        (["--rm_eb", "--normal", "z", "--location", "0.4"], 1 / 3),
        (["--rm_eb", "--normal", "xz", "--location", str(0.9 * R)], 4 / 13),
    ],
)
def test_averages_script_over_domain_and_slices(
    amr_ds, run_averages, options, fine_share
):
    """The mean level the script saves is the share of the fine grid."""

    def vfrac(field, data):
        return np.where(data["index", "x"].d < 0.25, 0.0, 1.0)

    fields = {
        "level": (lambda field, data: data["index", "grid_level"], ""),
        "vfrac": (vfrac, ""),
    }
    saved = run_averages(amr_ds, fields, ["--fields", "level", *options])
    assert list(saved.columns) == ["time", "level"]
    assert float(saved["level"].iloc[0]) == pytest.approx(fine_share)


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--normal", "z", "--location", "0.6"],
        ["--normal", "xz", "--location", "0.6"],
    ],
)
def test_averages_are_saved_in_the_units_of_the_field(run_averages, options):
    """With --SI a code_length is 1 m, but the weight of an average is in cm**3.

    Left in the units yt gives it, the average of a density would be 1e6 times too
    small, and that of a momentum, which is per square meter, 1e4 times.
    """
    units = {
        "density": "code_mass/code_length**3",
        "xmom": "code_mass/(code_time*code_length**2)",
        "temp": "K",
    }
    ds = yt.load_uniform_grid(
        {name: (np.full((4, 4, 4), 1.2), unit) for name, unit in units.items()},
        (4, 4, 4),
        length_unit="m",
        mass_unit="kg",
    )
    fields = {
        name: (lambda field, data: data["stream", field.name[1]], unit)
        for name, unit in units.items()
    }
    saved = run_averages(ds, fields, ["--SI", "--fields", *units, *options])
    assert [float(saved[name].iloc[0]) for name in units] == pytest.approx([1.2] * 3)


# Each axis has 16 of the finest cells, of its own width
FACE_BBOX = {"x": (0.0, 0.8), "y": (0.1, 1.3), "z": (-0.6, 1.0)}


@pytest.fixture(scope="module")
def face_ds():
    """Return a two level dataset whose cell faces are at decimals that floats round.

    The fine grid holds the finest cells 4 to 12 along each axis, so it covers a quarter
    of every plane that cuts it.
    """
    left, right = np.array(list(FACE_BBOX.values())).T
    width = (right - left) / 16
    grids = [
        {
            "level": level,
            "left_edge": left + first * width,
            "right_edge": left + last * width,
            "dimensions": [8] * 3,
            "unity": (np.ones((8, 8, 8)), ""),
        }
        for level, first, last in [(0, 0, 16), (1, 4, 12)]
    ]
    return yt.load_amr_grids(
        grids, [8] * 3, length_unit="cm", bbox=np.array([left, right]).T
    )


def test_slice_locations(face_ds):
    """The finest cells are 0.1 wide along z, which starts at -0.6."""
    # On a face, or within a millionth of a cell of one
    for location in (0.2, 0.2 + 5e-8, 0.2 - 5e-8):
        both_sides = averages.slice_locations(face_ds, "z", location)
        assert both_sides == pytest.approx([0.15, 0.25])

    for location in (0.23, 0.2 + 5e-7, 0.2 - 5e-7):
        assert averages.slice_locations(face_ds, "z", location) == [location]
    assert averages.slice_locations(face_ds, "xz", 0.2) == [0.2]


@pytest.mark.parametrize("normal", ["x", "y", "z"])
@pytest.mark.parametrize(
    "face, fine_share, offset",
    [
        (2, 0, 0),
        # The lower side of the fine grid: coarse cells below it, fine ones above
        (4, 1 / 8, -1 / 16),
        # Inside the fine grid: a face of both levels, then one of the fine level only,
        # where the coarse cells around the fine grid reach across the plane
        (6, 1 / 4, 0),
        (7, 1 / 4, 0),
        (12, 1 / 8, 1 / 16),
        # The upper edge of the domain, with cells below it only
        (16, 0, -1),
    ],
)
def test_slice_on_a_cell_face_is_averaged_over_both_sides(
    face_ds, run_averages, normal, face, fine_share, offset
):
    """There yt alone takes one side, all or part of both, part of one, or nothing.

    The mean level is the share of the fine grid. The mean position is where the plane
    is, unless the cells on its two sides differ: it is then offset by some share of the
    width of the finest cells.
    """
    left, right = FACE_BBOX[normal]
    width = (right - left) / 16
    location = left + face * width
    fields = {
        "level": (lambda field, data: data["index", "grid_level"], ""),
        "position": (lambda field, data: data["index", normal], "code_length"),
    }
    options = ["--normal", normal, "--location", f"{location:.6g}"]
    saved = run_averages(face_ds, fields, ["--fields", *fields, *options])
    assert float(saved["level"].iloc[0]) == pytest.approx(fine_share)
    assert float(saved["position"].iloc[0]) == pytest.approx(location + offset * width)


@pytest.mark.parametrize("body_width, fine_share", [(0.8, 1 / 4), (0.2, 2 / 7)])
def test_body_on_one_side_of_a_cell_face(face_ds, run_averages, body_width, fine_share):
    """--rm_eb leaves a body out above y = 0.7, over all of x or its first quarter.

    Below the plane the fine grid covers 1/4. Above it there is no fluid, or 3/4 of the
    plane with the same fine cells, so 2/4 out of 7/4 for both sides together.
    """

    def vfrac(field, data):
        body = (data["index", "y"].d > 0.7) & (data["index", "x"].d < body_width)
        return np.where(body, 0.0, 1.0)

    fields = {
        "level": (lambda field, data: data["index", "grid_level"], ""),
        "vfrac": (vfrac, ""),
    }
    options = ["--rm_eb", "--normal", "y", "--location", "0.7"]
    saved = run_averages(face_ds, fields, ["--fields", "level", *options])
    assert float(saved["level"].iloc[0]) == pytest.approx(fine_share)


@pytest.mark.parametrize("do_yt", [False, True])
def test_threshold_extraction_keeps_each_location_once(amr_ds, tmp_path, do_yt):
    ds_attributes = utils.get_attributes(amr_ds)
    comm = utils.SerialComm()
    ncells = threshold.do_threshold_extraction(
        dregion=amr_ds.all_data(),
        ds_attributes=ds_attributes,
        outformat="pkl",
        field="heat",
        value=1.5,
        outpath=str(tmp_path),
        fname="cells",
        comm=comm,
        rank=0,
        size=1,
        vmax=2.0,
        do_yt=do_yt,
        ds=amr_ds,
        extra_fields=["temp", "heat"],
    )

    df = pd.read_pickle(tmp_path / "cells.pkl")
    assert len(df) == ncells > 0
    assert list(df.columns) == [*threshold.CELL_COLUMNS, "heat", "temp"]
    assert df.attrs["field"] == "heat" and df.attrs["threshold"] == 1.5
    assert df.attrs["units"]["x"] == "cm"

    np.testing.assert_allclose(df["heat"], df["x"] + df["y"] + df["z"])
    np.testing.assert_allclose(df["temp"], 2.0 * df["x"])
    assert (df["heat"] > 1.5).all() and (df["heat"] < 2.0).all()
    assert set(df["level"]) == {0, 1}
    np.testing.assert_allclose(df["dx"], np.where(df["level"] == 0, 1 / 8, 1 / 16))

    # No coarse cell under the fine grid is kept
    coarse = df[df["level"] == 0]
    inside = np.all([(coarse[a] > 0.25) & (coarse[a] < 0.75) for a in "xyz"], axis=0)
    assert not inside.any()

    # The kept cells are every cell in the band, counted by brute force
    fine = (np.arange(8) + 0.5) / 16 + 0.25
    coarse_c = (np.arange(8) + 0.5) / 8
    fx, fy, fz = np.meshgrid(fine, fine, fine, indexing="ij")
    cx, cy, cz = np.meshgrid(coarse_c, coarse_c, coarse_c, indexing="ij")
    uncovered = ~np.all([(c > 0.25) & (c < 0.75) for c in (cx, cy, cz)], axis=0)
    fheat, cheat = fx + fy + fz, cx + cy + cz
    expected = np.count_nonzero((fheat > 1.5) & (fheat < 2.0)) + np.count_nonzero(
        uncovered & (cheat > 1.5) & (cheat < 2.0)
    )
    assert ncells == expected


def test_threshold_hdf5_and_xdmf_output(amr_ds, tmp_path):
    bounds = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
    threshold.do_threshold_extraction(
        dregion=amr_ds.all_data(),
        ds_attributes=utils.get_attributes(amr_ds),
        outformat="xdmf",
        field="heat",
        value=1.0,
        outpath=str(tmp_path),
        fname="cells",
        comm=utils.SerialComm(),
        rank=0,
        size=1,
        bounds=bounds,
        extra_fields=["temp"],
    )

    with h5py.File(tmp_path / "cells.hdf5", "r") as f:
        coords = f["Coord"][()]
        assert coords.shape[1] == 3 and len(coords) > 0
        assert f["dds"].shape == coords.shape
        assert len(f["Level"]) == len(f["heat"]) == len(f["temp"]) == len(coords)
        assert (coords[:, 0] <= 0.5).all()
        assert (f["heat"][()] > 1.0).all()
        assert f.attrs["field"] == "heat" and f.attrs["threshold"] == 1.0
        np.testing.assert_allclose(f.attrs["bounds"], bounds)

    xmf = (tmp_path / "cells.xmf").read_text()
    assert 'TopologyType="Polyvertex"' in xmf
    assert f'NumberOfElements="{len(coords)}"' in xmf
    for name in ("Coord", "dds", "Level", "heat", "temp"):
        assert f"cells.hdf5:/{name}" in xmf


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--fbounds", "1"], "--fbounds needs two values"),
        (["--view", "10"], "--view needs two values"),
        (["--bounds", "0", "0", "0", "1"], "--bounds needs six"),
        (["--bounds", "0", "0", "0", "1", "-1", "1"], "each low value below"),
        (["--max_points", "0"], "--max_points must be at least 1"),
    ],
)
def test_plot_threshold_args_are_checked(capsys, extra, message):
    with pytest.raises(SystemExit):
        plot_threshold.get_args(plot_threshold.get_parser(), [*DATA, *extra])
    assert message in capsys.readouterr().err


def test_plot_threshold_cells_and_axes():
    df = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 1.0, 1.0],
            "z": [0.0, 0.0, 0.0, 2.0],
            "dx": [0.5, 0.25, 0.25, 0.5],
            "dy": [0.5, 0.25, 0.25, 0.5],
            "dz": [0.5, 0.25, 0.25, 0.5],
        }
    )
    inside = plot_threshold.select_cells(df, bounds=(0.5, -1, -1, 2.5, 2, 2))
    assert list(inside["x"]) == [1.0, 2.0]
    assert len(plot_threshold.select_cells(df, max_points=3)) == 3

    np.testing.assert_allclose(plot_threshold.marker_sizes(df, 2.0), [8, 2, 2, 8])
    limits = plot_threshold.axis_limits(df)
    np.testing.assert_allclose(limits, [(-0.25, 3.25), (-0.25, 1.25), (-0.25, 2.25)])
    assert plot_threshold.axis_limits(df, (0, 1, 2, 3, 4, 5)) == [
        (0, 3),
        (1, 4),
        (2, 5),
    ]


def test_plot_threshold_from_extracted_cells(amr_ds, tmp_path, monkeypatch, capsys):
    datapath = tmp_path / "threshold"
    datapath.mkdir()
    threshold.do_threshold_extraction(
        dregion=amr_ds.all_data(),
        ds_attributes=utils.get_attributes(amr_ds),
        outformat="pkl",
        field="heat",
        value=1.5,
        outpath=str(datapath),
        fname="threshold_heat_1.5_test",
        comm=utils.SerialComm(),
        rank=0,
        size=1,
        extra_fields=["temp"],
    )

    matplotlib.use("Agg")
    outpath = tmp_path / "images"
    for extra in ([], ["--field", "temp", "--plot_log", "--up", "y"]):
        monkeypatch.setattr(
            "sys.argv",
            [
                "plot_threshold.py",
                *("--datapath", str(datapath), "--outpath", str(outpath)),
                *("--dpi", "50", "--max_points", "100"),
                *extra,
            ],
        )
        plot_threshold.main()

    assert sorted(p.name for p in outpath.iterdir()) == [
        "threshold_heat_1.5_test_heat_3d.png",
        "threshold_heat_1.5_test_temp_3d.png",
    ]
    assert "Plotting 100 of the" in capsys.readouterr().out

    # Without --outpath, main() would make outdata/images next to the working
    # directory, outside tmp_path
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_threshold.py",
            *("--datapath", str(tmp_path / "images")),
            *("--outpath", str(tmp_path / "no_images")),
        ],
    )
    with pytest.raises(SystemExit, match="No threshold_"):
        plot_threshold.main()
