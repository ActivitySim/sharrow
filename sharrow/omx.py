import logging
from pathlib import Path

import h5py
import openmatrix

logger = logging.getLogger("sharrow.omx")


def _initialize_omx_file(source: h5py.File, target: h5py.File) -> None:
    """Copy OMX metadata and ensure the standard HDF5 groups exist."""
    for name, value in source.attrs.items():
        target.attrs[name] = value
    for group_name in ("data", "lookup"):
        source_group = source[f"/{group_name}"]
        target_group = target["/"].require_group(group_name)
        for name, value in source_group.attrs.items():
            target_group.attrs[name] = value


def _copy_dataset(
    source_group: h5py.Group, target_group: h5py.Group, name: str
) -> None:
    """Copy one HDF5 dataset, replacing a same-named target if present."""
    if name in target_group:
        del target_group[name]
    source_group.copy(name, target_group, name=name)


def split_omx(source_file, dest_directory, global_lookups=False, n_chunks=None):
    """Split the matrices in an OMX file across smaller OMX files.

    Parameters
    ----------
    source_file : str or path-like
        OMX-format HDF5 file to split.
    dest_directory : str or path-like
        Directory in which to write the split files.
    global_lookups : bool, default False
        If true, copy all lookups into every matrix output. Otherwise, write
        each lookup to its own OMX file.
    n_chunks : int, optional
        Number of output matrix files. By default, write one file per matrix.
    """
    if n_chunks is not None and n_chunks < 1:
        raise ValueError("n_chunks must be a positive integer")

    source_path = Path(source_file)
    destination = Path(dest_directory)
    destination.mkdir(parents=True, exist_ok=True)

    with openmatrix.open_file(source_path, "r") as source:
        matrix_names = list(source["/data"].keys())
        if n_chunks is not None:
            chunk_names = [
                f"{source_path.stem}-chunk{number}.omx" for number in range(n_chunks)
            ]
        else:
            chunk_names = [f"{name}.omx" for name in matrix_names]
            # On case-insensitive filesystems (the macOS and Windows defaults),
            # names such as "Dist" and "DIST" map to one physical file, and
            # truncating it for the second matrix would silently lose the
            # first. Reject such names before writing any output.
            seen_names = {}
            for name in matrix_names:
                other = seen_names.setdefault(name.casefold(), name)
                if other != name:
                    raise ValueError(
                        f"matrices {other!r} and {name!r} differ only by case, so "
                        "their output files would collide on case-insensitive "
                        "filesystems; rename one or pass n_chunks"
                    )

        if not global_lookups:
            # Lookup files are opened with truncation. Reserve all filenames
            # before writing, counting only chunks that receive a matrix.
            reserved = {name.casefold() for name in chunk_names[: len(matrix_names)]}
            lookup_paths = {}
            for lookup_name in source["/lookup"]:
                filename = f"_{lookup_name}.omx"
                if filename.casefold() in reserved:
                    raise ValueError(
                        f"lookup {lookup_name!r} would collide with another "
                        f"output file at {filename!r}"
                    )
                reserved.add(filename.casefold())
                lookup_paths[lookup_name] = destination / filename

        output_paths = []
        initialized_outputs = set()
        for number, matrix_name in enumerate(matrix_names):
            output_path = destination / chunk_names[number % len(chunk_names)]
            output_paths.append(output_path)
            logger.info(f"writing {matrix_name} to {output_path}")
            # Truncate each output the first time it is used so rerunning a
            # split cannot preserve stale matrices or lookups. Later matrices
            # assigned to the same chunk append to the freshly initialized file.
            mode = "a" if output_path in initialized_outputs else "w"
            initialized_outputs.add(output_path)
            with openmatrix.open_file(output_path, mode) as target:
                _initialize_omx_file(source, target)
                _copy_dataset(source["/data"], target["/data"], matrix_name)

        if global_lookups:
            for output_path in dict.fromkeys(output_paths):
                with openmatrix.open_file(output_path, "a") as target:
                    for lookup_name in source["/lookup"]:
                        _copy_dataset(source["/lookup"], target["/lookup"], lookup_name)
        else:
            for lookup_name, output_path in lookup_paths.items():
                logger.info(f"writing {output_path}")
                with openmatrix.open_file(output_path, "w") as target:
                    _initialize_omx_file(source, target)
                    _copy_dataset(source["/lookup"], target["/lookup"], lookup_name)
