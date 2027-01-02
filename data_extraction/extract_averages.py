"""Extracts domain averaged quantities and saves for plotting."""

import os
import sys
import time

import numpy as np
import pandas as pd
import yt

sys.path.append(os.path.abspath(os.path.join(sys.argv[0], "../../")))
import ytscripts.utilities as utils  # noqa: E402
import ytscripts.ytargs as ytargs  # noqa: E402


def get_parser():
    """Get the parser."""
    ytparse = ytargs.ytExtractArgs()
    # Add in the arguments for the extract averages
    ytparse.average_args()

    return ytparse


def get_base_parser():
    """Get the base level parser primarily for documentation."""
    return get_parser().get_parser()


def get_args(parser):
    """Get the arguments from the parser."""
    # Parse the command line, merged with the input file if one is given
    args = parser.get_args()

    # Check to see if mutually inclusive argument are respected
    if args["normal"] and args["location"] is None:
        raise ValueError('"Location" needs to be defined for use with "normal".')

    # Return the parsed arguments
    return args


def slice_locations(ds, normal, location):
    """Return where to slice ds for an average over the plane at location.

    This is location itself, unless the plane lies on a face between two layers of the
    finest cells. yt takes the cells that reach across the plane, and there rounding
    decides which ones do: the layer above, the layer below, both or neither, and with
    mesh refinement not the same ones all along the plane. So this gives a location on
    each side of the face instead. Half a finest cell away from it, a slice takes every
    cell that touches the plane from that side, whatever its level.

    Diagonal planes need no second slice: the cells they only touch have no area.
    """
    if not utils.is_axis_normal(normal):
        return [location]

    axis = "xyz".index(normal)
    left_edge = utils.code_length_values(ds, ds.domain_left_edge)[axis]
    finest_grid = ds.index.select_grids(ds.index.max_level)[0]
    width = utils.code_length_values(ds, finest_grid.dds)[axis]

    cells = (location - left_edge) / width
    face = round(cells)
    if abs(cells - face) > 1e-6:
        return [location]
    return [left_edge + (face + side) * width for side in (-0.5, 0.5)]


def slice_data(ds, data, normal, location):
    """Return the part of data on the slice plane with this normal at location.

    For an axis normal the plane is axis = location; for a diagonal normal it is
    normal . r = location, with the unit normal.
    """
    if utils.is_axis_normal(normal):
        return ds.slice(axis="xyz".index(normal), coord=location, data_source=data)

    unit_normal = utils.parse_normal(normal)
    center = utils.plane_center(
        utils.code_length_values(ds, ds.domain_left_edge),
        utils.code_length_values(ds, ds.domain_right_edge),
        unit_normal,
        location,
    )
    return ds.cutting(unit_normal, center, data_source=data)


def average_weight(ds, normal=None, location=None):
    """Return the field that weights an average over the domain or a slice of ds.

    The domain average is weighted by cell volume. A slice, taken by slice_data with
    the same normal and location, is weighted by the area of the plane inside each
    cell. The volume would favor coarse cells there: a cell twice as wide covers 4
    times the area but has 8 times the volume.

    For an axis normal the area is the cell volume over the cell width along the
    normal. A diagonal plane cuts every cell differently, so the area is that of the
    polygon it cuts out, and a cell that it only clips at a corner counts for little.

    The slice weight is added to ds as the field ("index", "slice_weight"). yt lets the
    units of the weight into the average, so the area is given as a volume, of a layer
    one code_length thick. Averages then have the same units over a slice as over the
    domain.
    """
    volume = ("gas", "cell_volume")
    if not normal:
        return volume

    if utils.is_axis_normal(normal):
        axis = ds.coordinates.axis_name["xyz".index(normal)]

        def _slice_weight(field, data):
            return data[volume] / data["index", f"d{axis}"].d

    else:
        unit_normal = utils.parse_normal(normal)

        def _slice_weight(field, data):
            centers = [data["index", x].to("code_length").d for x in "xyz"]
            widths = [data["index", f"d{x}"].to("code_length").d for x in "xyz"]
            areas = utils.plane_cell_areas(centers, widths, unit_normal, location)
            return data.ds.arr(areas, "code_length**3")

    ds.add_field(
        ("index", "slice_weight"),
        function=_slice_weight,
        sampling_type="cell",
        units=ds.field_info[volume].units,
        force_override=True,
    )
    return ("index", "slice_weight")


def field_average(data, field, weight):
    """Return the weighted average of a field over data, in the units of the field.

    Only the number is saved, so its units matter. yt puts those of the weight into the
    average: with --SI, where a code_length is a meter, it gives a density per cubic
    centimeter, a millionth of the value per cubic meter.
    """
    average = data.mean(field, weight=weight)
    return average.to(data.ds.field_info[field].units)


def average_parts(parts, fields, weight):
    """Return the weighted average of each field over all parts together.

    The parts are the domain, one slice, or the slices on both sides of a cell face. Two
    slices count by their areas: with --rm_eb one can hold less fluid than the other, or
    none, and past the edge of the domain there are no cells at all.

    A coarse cell that reaches across the plane is in both slices and counts in both.
    This is why they stay apart: joined by ds.union, it would count only once.
    """
    if len(parts) == 1:
        return [field_average(parts[0], field, weight) for field in fields]

    # Finish one slice before the next: yt searches for the cells again at every change
    total_area = 0.0
    totals = np.zeros(len(fields))
    for part in parts:
        area = float(part.sum(weight))
        if area > 0:
            total_area += area
            totals += [area * float(field_average(part, f, weight)) for f in fields]
    return totals / total_area


def main():
    # Parse the input arguments
    parser = get_parser()
    args = get_args(parser)

    # Create the output directory
    if args["outpath"]:
        outpath = args["outpath"]
    else:
        outpath = os.path.abspath(
            os.path.join(sys.argv[0], "../../outdata", "averages")
        )
    os.makedirs(outpath, exist_ok=True)

    # Override the units if needed
    if args["SI"]:
        units_override = {
            "length_unit": (1.0, "m"),
            "time_unit": (1.0, "s"),
            "mass_unit": (1.0, "kg"),
            "velocity_unit": (1.0, "m/s"),
        }
        eb_var_name = "volFrac"
    else:
        units_override = None
        eb_var_name = "vfrac"

    # start timer
    if yt.is_root():
        start_time = time.time()

    # Load data files into dataset series
    ts, _ = utils.load_dataseries(
        datapath=args["datapath"],
        pname=args["pname"],
        units_override=units_override,
        nprocs=args["nprocs"],
        nskip=args["nskip"],
    )

    base_attributes = utils.get_attributes(ds=ts[0])

    if args["verbose"]:
        print(f"""The fields in this dataset are: {base_attributes["field_list"]}""")
        print(
            f"""The derived fields in this dataset are: """
            f"""{base_attributes["derived_field_list"]}"""
        )

    # A diagonal slice must cut through the domain; check before reading plotfiles
    if args["normal"] and not utils.is_axis_normal(args["normal"]):
        try:
            utils.plane_center(
                base_attributes["left_edge"].d,
                base_attributes["right_edge"].d,
                utils.parse_normal(args["normal"]),
                args["location"],
            )
        except ValueError as err:
            parser.get_parser().error(f"--location: {err}")

    # Loop over the dataseries
    # Share the plotfiles over MPI only when launched with mpirun or srun
    utils.enable_parallelism(no_mpi=args["no_mpi"])
    data_dict = {}
    for sto, ds in ts.piter(storage=data_dict, dynamic=True):
        sto.result_id = float(ds.current_time)

        all_data = ds.all_data()

        # Filter out the EB regions
        if args["rm_eb"]:
            data = ds.cut_region(all_data, [f"obj[('boxlib', '{eb_var_name}')] > 0.5"])
        else:
            data = all_data

        # Slice the data if requested, on both sides if the plane is a cell face
        parts = [data]
        if args["normal"]:
            parts = [
                slice_data(ds, data, args["normal"], location)
                for location in slice_locations(ds, args["normal"], args["location"])
            ]
        weight = average_weight(ds, args["normal"], args["location"])

        # Average the specified variables
        fields = [("boxlib", field) for field in args["fields"]]
        averages = average_parts(parts, fields, weight)
        sto.result = dict(zip(args["fields"], averages))

    if yt.is_root():
        # Convert into a pandas dataframe for storage
        # df = pd.DataFrame(data={"time": time}, columns=["time"])
        df = pd.DataFrame(data={"time": data_dict.keys()})

        # Loop over the dataframe and add the data
        for idx, cell in df.iterrows():
            for key, value in data_dict[cell["time"]].items():
                df.loc[idx, key] = value

        # Save the data for later
        df.to_pickle(os.path.join(outpath, f"""{args["name"]}.pkl"""))

        # print total time
        print(f"Total elapsed time = {time.time() - start_time} seconds")


if __name__ == "__main__":
    main()
