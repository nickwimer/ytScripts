"""Extracts domain averaged quantities and saves for plotting."""

import os
import sys
import time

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


def average_weight(ds, normal=None):
    """Return the field that weights an average over the domain or a slice of ds.

    The domain average is weighted by cell volume. A slice normal to an axis is
    weighted by the area of each cell in its plane, which is the cell volume over the
    cell width along the normal. The volume itself would favor coarse cells there: a
    cell twice as wide covers 4 times the area but has 8 times the volume. Diagonal
    slices are still weighted by volume.

    The slice weight is added to ds as the field ("index", "slice_weight"). yt lets the
    units of the weight into the average, so the area is given as a volume, of a layer
    one code_length thick. Averages then have the same units over a slice as over the
    domain.
    """
    volume = ("gas", "cell_volume")
    if not normal or not utils.is_axis_normal(normal):
        return volume

    axis = ds.coordinates.axis_name["xyz".index(normal)]

    def _slice_weight(field, data):
        return data[volume] / data["index", f"d{axis}"].d

    ds.add_field(
        ("index", "slice_weight"),
        function=_slice_weight,
        sampling_type="cell",
        units=ds.field_info[volume].units,
        force_override=True,
    )
    return ("index", "slice_weight")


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

        # Slice the data if requested
        if args["normal"]:
            data = slice_data(ds, data, args["normal"], args["location"])
        weight = average_weight(ds, args["normal"])

        # Loop over the specified variables
        tmp_data = {}
        for field in args["fields"]:
            tmp_data[field] = data.mean(("boxlib", field), weight=weight)

        sto.result = tmp_data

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
