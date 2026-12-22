import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import openmatrix
import pytest
import xarray as xr

from sharrow.omx import split_omx
from sharrow.translate import omx_to_zarr


@pytest.fixture
def omx_file(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """Create a representative OMX-format HDF5 file for utility tests."""
    matrices = {
        "DIST": np.arange(9, dtype=np.float32).reshape(3, 3),
        "TIME__AM": np.arange(10, 19, dtype=np.float32).reshape(3, 3),
        "TIME__PM": np.arange(20, 29, dtype=np.float32).reshape(3, 3),
    }
    path = tmp_path / "skims.omx"
    with openmatrix.open_file(path, "w") as handle:
        for name, values in matrices.items():
            handle.create_matrix(name, obj=values, chunks=(2, 2))
        handle.create_mapping("taz", [101, 102, 103])
    return path, matrices


def test_split_omx_with_global_lookups(omx_file, tmp_path):
    """Matrix chunks retain datasets, compression, lookups, and OMX metadata."""
    source_path, matrices = omx_file
    destination = tmp_path / "global-lookups"

    split_omx(source_path, destination, global_lookups=True, n_chunks=2)

    matrix_names = set()
    for chunk_number in range(2):
        with h5py.File(destination / f"skims-chunk{chunk_number}.omx") as handle:
            assert tuple(handle.attrs["SHAPE"]) == (3, 3)
            np.testing.assert_array_equal(handle["lookup/taz"], [101, 102, 103])
            for name, dataset in handle["data"].items():
                matrix_names.add(name)
                assert dataset.compression == "gzip"
                np.testing.assert_array_equal(dataset, matrices[name])
    assert matrix_names == set(matrices)


@pytest.mark.parametrize("reader", ["ndarray_from_cframe", "schunk_from_cframe"])
def test_blosc2_frame_uses_one_decoder_thread(monkeypatch, reader):
    """Limit nested parallelism without changing other Blosc2 users' settings."""
    from sharrow import omx_reader

    blosc2 = pytest.importorskip("blosc2")
    values = np.arange(1024, dtype=np.float32).reshape(32, 32)
    if reader == "ndarray_from_cframe":
        data = blosc2.asarray(values).to_cframe()
    else:
        data = blosc2.SChunk(data=values.ravel()).to_cframe()

    previous = blosc2.set_nthreads(16)
    try:
        # Keep the actual frame available to inspect its local decoder settings.
        frame = getattr(blosc2, reader)(data)
        monkeypatch.setattr(blosc2, reader, lambda payload: frame)
        decoded = omx_reader._decode_blosc2_cframe(data)
        assert bytes(decoded) == values.tobytes()
        assert blosc2.nthreads == 16
        params = getattr(frame, "schunk", frame).dparams
        assert (
            params["nthreads"] if isinstance(params, dict) else params.nthreads
        ) == 1
    finally:
        blosc2.set_nthreads(previous)


def test_gzip_omx_load_without_filter_packages(omx_file):
    """Standard HDF5 filters still work if compression imports fail."""
    source_path, _ = omx_file
    code = """
import builtins
import sys

real_import = builtins.__import__


def import_without_filters(name, *args, **kwargs):
    if name.split('.', 1)[0] in {'blosc2', 'hdf5plugin'}:
        raise ImportError(f'blocked compression dependency: {name}')
    return real_import(name, *args, **kwargs)


builtins.__import__ = import_without_filters
import sharrow as sh
from sharrow import omx_reader

assert omx_reader.blosc2 is None
assert omx_reader.hdf5plugin is None
dataset = sh.dataset.from_omx_3d(
    sys.argv[1], time_periods=['AM', 'PM'], load='eager'
)
assert dataset['TIME'].shape == (3, 3, 2)
"""
    subprocess.run(
        [sys.executable, "-c", code, str(source_path)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_missing_omx_filter_diagnostic(omx_file, monkeypatch):
    """Explain unavailable filters while preserving unrelated HDF5 errors."""
    from sharrow import omx_reader

    def fail_read(self, out):
        raise OSError("HDF5 read failed")

    monkeypatch.setattr(h5py.Dataset, "read_direct", fail_read)
    monkeypatch.setattr(omx_reader, "_read_filter_pipeline", lambda ds: [(32026, ())])
    source_path, _ = omx_file
    with h5py.File(source_path) as handle:
        matrix = handle["/data/DIST"]
        out = np.empty(matrix.shape)
        monkeypatch.setattr(h5py.h5z, "filter_avail", lambda fid: False)
        with pytest.raises(OSError, match=r"/data/DIST.*skims.omx.*32026.*hdf5plugin"):
            omx_reader._fallback_read(matrix, out)
        monkeypatch.setattr(h5py.h5z, "filter_avail", lambda fid: True)
        with pytest.raises(OSError, match="^HDF5 read failed$"):
            omx_reader._fallback_read(matrix, out)


def test_split_omx_with_separate_lookups(omx_file, tmp_path):
    """The default split writes each lookup to a standalone OMX file."""
    source_path, matrices = omx_file
    destination = tmp_path / "separate-lookups"

    split_omx(source_path, destination)

    for name, values in matrices.items():
        with h5py.File(destination / f"{name}.omx") as handle:
            assert list(handle["data"]) == [name]
            assert list(handle["lookup"]) == []
            np.testing.assert_array_equal(handle[f"data/{name}"], values)
    with h5py.File(destination / "_taz.omx") as handle:
        assert list(handle["data"]) == []
        np.testing.assert_array_equal(handle["lookup/taz"], [101, 102, 103])


def test_split_omx_replaces_existing_matrix_outputs(omx_file, tmp_path):
    """Rerunning a split removes stale matrices and previously copied lookups."""
    source_path, matrices = omx_file
    destination = tmp_path / "rerun"

    split_omx(source_path, destination, global_lookups=True, n_chunks=2)
    with h5py.File(destination / "skims-chunk0.omx", "a") as handle:
        handle.create_dataset("data/STALE", data=np.zeros((3, 3)))

    split_omx(source_path, destination, global_lookups=False, n_chunks=2)

    for chunk_number in range(2):
        expected_names = {
            name for number, name in enumerate(matrices) if number % 2 == chunk_number
        }
        with h5py.File(destination / f"skims-chunk{chunk_number}.omx") as handle:
            assert set(handle["data"]) == expected_names
            assert list(handle["lookup"]) == []


def test_split_omx_rejects_names_differing_only_by_case(tmp_path):
    """Case-colliding matrix names must not silently overwrite each other.

    On case-insensitive filesystems "Dist.omx" and "DIST.omx" are one file, so
    the per-matrix split refuses such names before writing anything. Chunked
    output names do not depend on matrix names, so both matrices are kept.
    """
    source_path = tmp_path / "skims.omx"
    lower = np.arange(9, dtype=np.float32).reshape(3, 3)
    upper = lower + 100
    with openmatrix.open_file(source_path, "w") as handle:
        handle.create_matrix("Dist", obj=lower)
        handle.create_matrix("DIST", obj=upper)

    destination = tmp_path / "per-matrix"
    with pytest.raises(ValueError, match="'DIST' and 'Dist' differ only by case"):
        split_omx(source_path, destination)
    assert list(destination.iterdir()) == []

    chunked = tmp_path / "chunked"
    split_omx(source_path, chunked, n_chunks=1)
    with h5py.File(chunked / "skims-chunk0.omx") as handle:
        np.testing.assert_array_equal(handle["data/Dist"], lower)
        np.testing.assert_array_equal(handle["data/DIST"], upper)


def test_omx_to_zarr(omx_file, tmp_path):
    """OMX conversion reads HDF5 matrices into the expected Zarr dimensions."""
    source_path, matrices = omx_file
    destination = tmp_path / "skims.zarr"

    omx_to_zarr(source_path, destination, time_periods=["AM", "PM"])

    with xr.open_zarr(destination) as dataset:
        np.testing.assert_array_equal(dataset["DIST"], matrices["DIST"])
        np.testing.assert_array_equal(
            dataset["TIME"].sel(time_period="AM"), matrices["TIME__AM"]
        )
        np.testing.assert_array_equal(
            dataset["TIME"].sel(time_period="PM"), matrices["TIME__PM"]
        )
        np.testing.assert_array_equal(dataset.coords["otaz"], [101, 102, 103])


@pytest.mark.parametrize("precision", [None, 32])
def test_omx_to_zarr_precision_and_storage_chunks(tmp_path, precision):
    """Conversion preserves float64 by default and bounds spatial/period chunks."""
    import json

    source = tmp_path / "precise.omx"
    destination = tmp_path / "precise.zarr"
    values = np.full((300, 270), 1.0000000001, dtype="float64")
    with openmatrix.open_file(source, "w") as handle:
        handle.create_matrix("DIST", obj=values)
        handle.create_matrix("TIME__AM", obj=values)
        handle.create_matrix("TIME__PM", obj=values * 2)
        handle.create_matrix(
            "COUNTS", obj=np.full(values.shape, 2**54 + 1, dtype="int64")
        )
    kwargs = {} if precision is None else {"max_float_precision": precision}
    omx_to_zarr(
        source,
        destination,
        time_periods=["AM", "PM"],
        index_names=("origin", "destination", "period"),
        **kwargs,
    )
    dtype = "float64" if precision is None else "float32"
    with xr.open_zarr(destination) as result:
        assert result.DIST.dtype == np.dtype(dtype)
        assert result.TIME.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(result.DIST, values.astype(dtype))
        np.testing.assert_array_equal(
            result.TIME.sel(period="AM"), values.astype(dtype)
        )
        np.testing.assert_array_equal(
            result.TIME.sel(period="PM"), (values * 2).astype(dtype)
        )
        np.testing.assert_array_equal(result.COUNTS, 2**54 + 1)
    for name, chunks in [("DIST", [256, 256]), ("TIME", [256, 256, 1])]:
        metadata = json.loads((destination / name / ".zarray").read_text())
        assert metadata["chunks"] == chunks


def test_omx_to_zarr_rejects_existing_dtype_mismatch(tmp_path):
    """Rewriting a store must not silently keep an older, narrower dtype.

    Appending into an existing Zarr array keeps that array's dtype, so a
    float32 store from an earlier conversion would truncate float64 values.
    """
    source = tmp_path / "precise.omx"
    destination = tmp_path / "precise.zarr"
    values = np.full((3, 3), 1.0000000001, dtype="float64")
    with openmatrix.open_file(source, "w") as handle:
        handle.create_matrix("DIST", obj=values)
        handle.create_matrix("TIME__AM", obj=values)

    omx_to_zarr(source, destination, time_periods=["AM"], max_float_precision=32)
    # A rerun with matching dtypes still appends into the existing store.
    omx_to_zarr(source, destination, time_periods=["AM"], max_float_precision=32)

    with pytest.raises(ValueError, match="dtype float32.*dtype float64"):
        omx_to_zarr(source, destination, time_periods=["AM"])
    with xr.open_zarr(destination) as result:
        assert result.DIST.dtype == np.float32
        assert result.TIME.dtype == np.float32


@pytest.mark.parametrize("coordinate", ["otaz", "time_period"])
def test_omx_to_zarr_rejects_reordered_coordinates(omx_file, tmp_path, coordinate):
    """Appending matrices must not relabel data already in the store."""
    source, matrices = omx_file
    destination = tmp_path / "skims.zarr"
    periods = ["AM", "PM"]
    omx_to_zarr(source, destination, time_periods=periods)
    incoming = tmp_path / "new.omx"
    zones = [101, 102, 103]
    with openmatrix.open_file(incoming, "w") as handle:
        handle.create_matrix("NEW__AM", obj=matrices["DIST"])
        handle.create_mapping("taz", zones[::-1] if coordinate == "otaz" else zones)

    with pytest.raises(ValueError, match=f"coordinate '{coordinate}'"):
        omx_to_zarr(
            incoming,
            destination,
            time_periods=periods[::-1] if coordinate == "time_period" else periods,
        )
    with xr.open_zarr(destination) as result:
        assert "NEW" not in result
        np.testing.assert_array_equal(result.otaz, zones)
        np.testing.assert_array_equal(result.time_period, periods)
        np.testing.assert_array_equal(
            result.TIME.sel(time_period="AM"), matrices["TIME__AM"]
        )


@pytest.mark.parametrize(
    "matrix, lookups, chunks",
    [
        ("_taz", ["taz"], None),
        ("DIST", ["taz", "TAZ"], None),
        ("DIST", ["skims-chunk0"], 1),
    ],
)
def test_split_omx_rejects_lookup_collisions(tmp_path, matrix, lookups, chunks):
    """Separate lookup files must have unique names across all outputs."""
    source = tmp_path / "_skims.omx"
    with openmatrix.open_file(source, "w") as handle:
        handle.create_matrix(matrix, obj=np.eye(3))
        for name in lookups:
            handle.create_mapping(name, [1, 2, 3])
    destination = tmp_path / "split"
    with pytest.raises(ValueError, match="lookup.*collide"):
        split_omx(source, destination, n_chunks=chunks)
    assert list(destination.iterdir()) == []


def test_omx_to_zarr_accepts_empty_directory(omx_file, tmp_path):
    """A pre-created directory is a valid destination for a new store."""
    source, matrices = omx_file
    destination = tmp_path / "empty.zarr"
    destination.mkdir()
    omx_to_zarr(source, destination, time_periods=["AM", "PM"])
    with xr.open_zarr(destination) as result:
        np.testing.assert_array_equal(result.DIST, matrices["DIST"])
