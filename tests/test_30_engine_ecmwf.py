import concurrent.futures
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xarray_ecmwf import engine_ecmwf

REQUEST = {"dataset": "dummy-dataset", "variable": ["dummy_variable"]}


# every download of the request gets the same file name, as with CDS
class DummyClient:
    def __init__(self, client_kwargs: dict[str, Any]) -> None:
        self.downloads = 0
        self.downloads_lock = threading.Lock()

    def submit_and_wait_on_result(self, request: dict[str, Any]) -> Any:
        return request

    def get_filename(self, result: Any) -> str:
        return "request.grib"

    def download(self, result: Any, target: str | None = None) -> str:
        assert target is not None
        # += isn't atomic: concurrent downloads could lose a count
        with self.downloads_lock:
            self.downloads += 1
            download = self.downloads
        Path(target).write_text(f"download {download}")
        return target


# the dataset records the file it was opened from
def open_dummy(path: str, **kwargs: Any) -> xr.Dataset:
    return xr.Dataset(
        {"t": ("time", np.zeros(3))}, coords={"time": [0, 1, 2]}, attrs={"path": path}
    )


# a downloaded file that can't be opened, like a corrupt GRIB
def open_broken(path: str, **kwargs: Any) -> xr.Dataset:
    raise ValueError(f"can't open {path}")


# reads the request once, and returns the path of the file read
def read_once(
    tmp_path: Path, data_files: str = "keep", client: DummyClient | None = None
) -> str:
    cacher = engine_ecmwf.DatasetCacher(
        client or DummyClient({}),
        open_dummy,
        cache_folder=str(tmp_path),
        data_files=data_files,
    )
    with cacher.open_data_file_and_clean(REQUEST) as ds:
        return str(ds.attrs["path"])


# several processes can build the same .zarr schema sample at once: each one
# writes its own copy under a temporary name, and the first copy renamed into
# place is the one everybody opens.


def open_sample(cache_folder: Path) -> xr.Dataset:
    cacher = engine_ecmwf.DatasetCacher(
        DummyClient({}), open_dummy, cache_folder=str(cache_folder)
    )
    with cacher.cached_empty_dataset(REQUEST) as ds:
        return ds


def test_cached_empty_dataset_keeps_the_sample_saved_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    to_zarr = xr.Dataset.to_zarr

    def to_zarr_after_another_process(
        self: xr.Dataset, store: Any, *args: Any, **kw: Any
    ) -> Any:
        sample = os.path.splitext(store)[0]
        # another process saves its complete sample while this one is writing
        to_zarr(self.assign_attrs(saved_by="another process"), sample, *args, **kw)
        return to_zarr(self, store, *args, **kw)

    monkeypatch.setattr(xr.Dataset, "to_zarr", to_zarr_after_another_process)

    ds = open_sample(tmp_path)

    assert ds.attrs["saved_by"] == "another process"
    assert len([name for name in os.listdir(tmp_path) if ".zarr" in name]) == 1


def test_robust_save_to_file_removes_a_folder_it_failed_to_write(
    tmp_path: Path,
) -> None:
    def failing_saver(target: str) -> None:
        os.makedirs(os.path.join(target, "half-written"))
        raise ValueError("write failed")

    with pytest.raises(ValueError):
        engine_ecmwf.robust_save_to_file(failing_saver, (), str(tmp_path / "a.zarr"))

    assert os.listdir(tmp_path) == []


def test_robust_save_to_file_raises_when_a_file_can_not_be_renamed(
    tmp_path: Path,
) -> None:
    os.makedirs(tmp_path / "a.grib" / "not-a-grib")

    with pytest.raises(OSError):
        engine_ecmwf.robust_save_to_file(
            lambda target: Path(target).touch(), (), str(tmp_path / "a.grib")
        )

    assert os.listdir(tmp_path) == ["a.grib"]


# with data_files="delete" or "refresh" each read downloads its own copy and deletes
# only that one, so readers don't delete each other's files


@pytest.mark.parametrize("data_files, files_left", [("delete", 0), ("refresh", 2)])
def test_readers_keep_their_own_files(
    tmp_path: Path, data_files: str, files_left: int
) -> None:
    client = DummyClient({})
    cacher = engine_ecmwf.DatasetCacher(
        client, open_dummy, cache_folder=str(tmp_path), data_files=data_files
    )

    # two readers of the same request at the same time
    with cacher.open_data_file_and_clean(REQUEST) as outer:
        with cacher.open_data_file_and_clean(REQUEST):
            pass
        assert os.path.exists(outer.attrs["path"])

    assert client.downloads == 2
    assert len(os.listdir(tmp_path)) == files_left
    # a refresh links its copy into the cache
    assert os.path.exists(tmp_path / "request.grib") == (data_files == "refresh")


# a downloaded file that can't be opened is deleted, and the cached one is kept
@pytest.mark.parametrize("data_files", ["delete", "refresh"])
def test_a_private_copy_that_cannot_be_opened_is_deleted(
    tmp_path: Path, data_files: str
) -> None:
    cached = tmp_path / "request.grib"
    cached.write_text("cached by an earlier run")
    cacher = engine_ecmwf.DatasetCacher(
        DummyClient({}), open_broken, cache_folder=str(tmp_path), data_files=data_files
    )

    with pytest.raises(ValueError):
        with cacher.open_data_file_and_clean(REQUEST):
            pass

    assert cached.read_text() == "cached by an earlier run"
    assert os.listdir(tmp_path) == ["request.grib"]


@pytest.mark.parametrize("old_key", ["cache_file", "cache_data_files"])
def test_open_dataset_names_the_new_key_for_old_ones(old_key: str) -> None:
    with pytest.raises(TypeError, match="replaced by 'data_files'"):
        xr.open_dataset(
            REQUEST,
            engine="ecmwf",
            request_client_class=DummyClient,
            cache_kwargs={old_key: False},
        )


# indexpath is a cfgrib option: other engines, e.g. h5netcdf, fail on it.
#   data_files None: not set, so the default, delete
@pytest.mark.parametrize(
    "engine, data_files, indexpath",
    [
        ("cfgrib", "delete", ""),
        ("h5netcdf", "delete", None),
        ("cfgrib", "refresh", ""),
        ("cfgrib", None, ""),
    ],
)
def test_open_dataset_passes_indexpath_only_to_cfgrib(
    tmp_path: Path, engine: str, data_files: str | None, indexpath: str | None
) -> None:
    indexpaths = []

    def open_recording_indexpath(path: str, **kwargs: Any) -> xr.Dataset:
        indexpaths.append(kwargs.get("indexpath"))
        return open_dummy(path)

    cache_kwargs = {"cache_folder": str(tmp_path)}
    if data_files:
        cache_kwargs["data_files"] = data_files
    xr.open_dataset(
        REQUEST,
        engine="ecmwf",
        request_client_class=DummyClient,
        cache_kwargs=cache_kwargs,
        open_dataset_kwargs={"engine": engine},
        open_dataset=open_recording_indexpath,
    )

    assert indexpaths == [indexpath]


def test_data_files_delete_is_the_default(tmp_path: Path) -> None:
    cacher = engine_ecmwf.DatasetCacher(
        DummyClient({}), open_dummy, cache_folder=str(tmp_path)
    )

    with cacher.open_data_file_and_clean(REQUEST):
        pass

    assert os.listdir(tmp_path) == []


def test_data_files_keep_reuses_and_keeps_the_file(tmp_path: Path) -> None:
    client = DummyClient({})
    read_once(tmp_path, client=client)
    read_path = read_once(tmp_path, client=client)

    cached = tmp_path / "request.grib"
    assert client.downloads == 1
    assert cached.read_text() == "download 1"
    # a relative link, so that it works wherever the cache folder is mounted
    assert os.readlink(cached) == os.path.basename(read_path)
    # the file read is the one linked, not the link: if a refresh deletes it, the
    #   read fails instead of reading fields of the new file
    assert read_path == os.path.realpath(cached)
    assert len(os.listdir(tmp_path)) == 2


# the download lock is per host: another worker pod can link its copy first


def test_data_files_keep_uses_the_copy_linked_first(tmp_path: Path) -> None:
    class OtherPodFirstClient(DummyClient):
        def download(self, result: Any, target: str | None = None) -> str:
            (tmp_path / "request-otherpod.grib").write_text("another pod's download")
            os.symlink("request-otherpod.grib", tmp_path / "request.grib")
            return super().download(result, target)

    read_path = read_once(tmp_path, client=OtherPodFirstClient({}))

    assert read_path.endswith("request-otherpod.grib")
    assert sorted(os.listdir(tmp_path)) == ["request-otherpod.grib", "request.grib"]


def test_data_files_keep_deletes_its_download_if_it_cannot_link_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(src: str, dst: str) -> None:
        raise PermissionError("symbolic links aren't supported")

    monkeypatch.setattr(os, "symlink", no_links)

    with pytest.raises(PermissionError):
        read_once(tmp_path)

    assert os.listdir(tmp_path) == []


def test_data_files_keep_downloads_again_a_file_deleted_by_hand(
    tmp_path: Path,
) -> None:
    os.symlink("request-deleted.grib", tmp_path / "request.grib")
    client = DummyClient({})

    read_once(tmp_path, client=client)

    assert client.downloads == 1
    assert (tmp_path / "request.grib").read_text() == "download 1"
    assert len(os.listdir(tmp_path)) == 2


# open_data_file_and_clean tries again a failed download, like polytope's empty
# files, but not an error raised inside its with block, e.g. while loading the
# values


def test_open_data_file_and_clean_tries_again_a_failed_download(
    tmp_path: Path,
) -> None:
    class EmptyFirstClient(DummyClient):
        def download(self, result: Any, target: str | None = None) -> str:
            path = super().download(result, target)
            if self.downloads == 1:
                raise RuntimeError("polytope returned an empty file")
            return path

    client = EmptyFirstClient({})

    read_once(tmp_path, client=client)

    assert client.downloads == 2
    assert (tmp_path / "request.grib").read_text() == "download 2"
    assert len(os.listdir(tmp_path)) == 2


def test_open_data_file_and_clean_does_not_try_again_an_error_inside_the_with_block(
    tmp_path: Path,
) -> None:
    client = DummyClient({})
    cacher = engine_ecmwf.DatasetCacher(
        client, open_dummy, data_files="delete", cache_folder=str(tmp_path)
    )

    with pytest.raises(RuntimeError, match="raised while loading the values"):
        with cacher.open_data_file_and_clean(REQUEST):
            raise RuntimeError("raised while loading the values")

    assert client.downloads == 1


# with data_files="refresh" each read downloads the data file again, reads its own
# copy, then points the link to it and deletes the old file


def test_data_files_refresh_downloads_again_and_refreshes_the_cache(
    tmp_path: Path,
) -> None:
    old = read_once(tmp_path)
    Path(old + ".5b7b6.idx").write_text("cfgrib index of the old file")

    new = os.path.basename(read_once(tmp_path, "refresh"))

    # the link points to the new file; the old file and its index are deleted
    assert os.readlink(tmp_path / "request.grib") == new
    assert sorted(os.listdir(tmp_path)) == sorted([new, "request.grib"])


# a link made by hand to a file outside the cache folder: refresh moves the link,
# but must not delete that file
def test_data_files_refresh_deletes_only_files_in_the_cache_folder(
    tmp_path: Path,
) -> None:
    archived = tmp_path / "archive.grib"
    archived.write_text("an archived file")
    cache_folder = tmp_path / "cache"
    cache_folder.mkdir()
    os.symlink(str(archived), cache_folder / "request.grib")

    new = os.path.basename(read_once(cache_folder, "refresh"))

    assert os.readlink(cache_folder / "request.grib") == new
    assert archived.read_text() == "an archived file"


def test_data_files_refresh_keeps_the_read_if_the_cache_cannot_be_updated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    old = read_once(tmp_path)

    def replace_denied(src: str, dst: str) -> None:
        raise PermissionError(f"can't replace {dst}")

    monkeypatch.setattr(os, "replace", replace_denied)

    read_once(tmp_path, "refresh")

    # the link and the old file are untouched
    assert "failed to replace" in caplog.text
    assert os.path.realpath(tmp_path / "request.grib") == old
    assert sorted(os.listdir(tmp_path)) == sorted(
        [os.path.basename(old), "request.grib"]
    )


def test_data_files_rejects_an_unknown_value() -> None:
    with pytest.raises(ValueError, match="'data_files' must be in"):
        engine_ecmwf.DatasetCacher(DummyClient({}), data_files="refesh")


# downloads that may overlap wait for each other to start: if they ran one at a
#   time, the first one would fail with a timeout
class ParallelClient(DummyClient):
    def __init__(self, client_kwargs: dict[str, Any]) -> None:
        super().__init__(client_kwargs)
        self.barrier = threading.Barrier(2, timeout=1)

    # one data file per dataset, so different requests don't share a cache path
    def get_filename(self, result: Any) -> str:
        return f"{result['dataset']}.grib"

    def download(self, result: Any, target: str | None = None) -> str:
        self.barrier.wait()
        return super().download(result, target)


# reads each request on its own thread, and returns the paths of the files read
def read_concurrently(
    tmp_path: Path,
    data_files: str,
    client: DummyClient,
    requests: list[dict[str, Any]],
) -> list[str]:
    cacher = engine_ecmwf.DatasetCacher(
        client, open_dummy, cache_folder=str(tmp_path), data_files=data_files
    )

    def read(request: dict[str, Any]) -> str:
        with cacher.open_data_file_and_clean(request) as ds:
            return str(ds.attrs["path"])

    with concurrent.futures.ThreadPoolExecutor(len(requests)) as pool:
        return list(pool.map(read, requests))


# with data_files="delete" and "refresh" each read downloads its private copy, so
#   downloads of the same request overlap; with "keep" only different requests do
@pytest.mark.parametrize(
    "data_files, requests",
    [
        ("delete", [REQUEST, REQUEST]),
        ("refresh", [REQUEST, REQUEST]),
        ("keep", [REQUEST, REQUEST | {"dataset": "other-dataset"}]),
    ],
)
def test_downloads_that_may_overlap_run_in_parallel(
    tmp_path: Path, data_files: str, requests: list[dict[str, Any]]
) -> None:
    client = ParallelClient({})
    read_concurrently(tmp_path, data_files, client, requests)
    assert client.downloads == 2


# with data_files="keep" concurrent reads of the same request all read the file
#   linked in the cache. Usually it's downloaded once, but xarray creates a new
#   key's lock with a check-then-set, so two readers may both download it
def test_data_files_keep_reads_share_the_cached_file(tmp_path: Path) -> None:
    class SlowClient(DummyClient):
        def download(self, result: Any, target: str | None = None) -> str:
            time.sleep(0.2)
            return super().download(result, target)

    client = SlowClient({})
    paths = read_concurrently(tmp_path, "keep", client, [REQUEST] * 4)
    assert set(paths) == {os.path.realpath(tmp_path / "request.grib")}


# the data file is the request itself, saved as JSON
class JsonClient(DummyClient):
    def get_filename(self, result: Any) -> str:
        return f"{result['day']}.json"

    def download(self, result: Any, target: str | None = None) -> str:
        assert target is not None
        Path(target).write_text(json.dumps(result))
        return target


def read_dates(path: str) -> pd.DatetimeIndex:
    request = json.loads(Path(path).read_text())
    days = np.atleast_1d(request["day"])
    return pd.DatetimeIndex(
        [f"2002-01-{day}T{hour}" for day in days for hour in request["time"]]
    )


def hours_of_january(dates: Any) -> Any:
    return (pd.DatetimeIndex(dates) - pd.Timestamp("2002-01-01")) / pd.Timedelta("1h")


# as cfgrib opens a GRIB: along time and step, with valid_time next to them, or along the
#   time_dims asked for. The value of each field is the hour of January it describes
def fields_as_cfgrib(time: Any, step: Any, kwargs: dict[str, Any]) -> xr.Dataset:
    kwargs = kwargs | (kwargs.get("backend_kwargs") or {})
    time_dims = kwargs.get("time_dims", ["time", "step"])
    fields = pd.DataFrame({"time": time, "step": step, "valid_time": time + step})
    fields["tp"] = hours_of_january(time + step)
    ds = fields.set_index(time_dims)[["tp"]].to_xarray()
    ds = ds.expand_dims(latitude=[10.0, 0.0], axis=len(time_dims))
    if time_dims == ["time", "step"]:
        ds = ds.assign_coords(valid_time=ds["time"] + ds["step"])
    return ds.squeeze([dim for dim in time_dims if ds.sizes[dim] == 1])


# ERA5 precipitation comes from forecasts started at 06:00 and 18:00, 1 to 12 hours before.
#   Here the first forecast is the one of 1 January at 06:00
def open_precipitation(path: str, **kwargs: Any) -> xr.Dataset:
    dates = read_dates(path)
    dates = dates[dates > pd.Timestamp("2002-01-01T06")]
    step = pd.to_timedelta((dates.hour - 7) % 12 + 1, unit="h")
    return fields_as_cfgrib(dates - step, step, kwargs)


def open_request(
    cache_folder: Path,
    request: dict[str, Any],
    open_dataset: Any = open_precipitation,
    cache_kwargs: dict[str, Any] = {},
    **kwargs: Any,
) -> xr.Dataset:
    return xr.open_dataset(
        REQUEST | {"year": ["2002"], "month": ["01"]} | request,
        engine="ecmwf",
        request_client_class=JsonClient,
        cache_kwargs={"cache_folder": str(cache_folder)} | cache_kwargs,
        open_dataset=open_dataset,
        # one dask chunk per request chunk
        chunks={},
        **kwargs,
    )


# the schema file gives the dataset its dimensions, so it depends on how the data file is
#   opened, not only on the request

TWO_DAYS = {"day": ["15", "16"], "time": ["00:00", "12:00"]}
VALID_TIME = {
    "open_dataset_kwargs": {"backend_kwargs": {"time_dims": ["valid_time"]}},
    "request_chunker_kwargs": {"time_dim": "valid_time"},
}


def open_one_latitude(path: str, **kwargs: Any) -> xr.Dataset:
    return open_precipitation(path, **kwargs).isel(latitude=[0])


@pytest.mark.parametrize(
    "one_way, other_way",
    [
        ({}, VALID_TIME),
        ({"open_dataset_kwargs": {"time_dims": ["time", "step"]}}, VALID_TIME),
        (VALID_TIME, VALID_TIME | {"open_dataset": open_one_latitude}),
        ({}, {"request_chunker_kwargs": {"merge_date_time": False}}),
    ],
)
def test_a_request_can_be_opened_in_two_ways_with_one_cache_folder(
    tmp_path: Path, one_way: dict[str, Any], other_way: dict[str, Any]
) -> None:
    # two steps of the forecast of 06:00
    request = {"day": ["15", "16"], "time": ["07:00", "08:00"]}
    chunks = {"day": 1}
    open_request(tmp_path / "used", request, request_chunks=chunks, **one_way)

    ds = open_request(tmp_path / "used", request, request_chunks=chunks, **other_way)

    expected = open_request(
        tmp_path / "new", request, request_chunks=chunks, **other_way
    )
    xr.testing.assert_identical(ds.compute(), expected.compute())


# with data_files="keep" cfgrib saves an index: that doesn't change the dimensions
def test_schema_files_are_the_same_for_every_data_files_option(tmp_path: Path) -> None:
    for data_files in ["delete", "refresh", "keep"]:
        open_request(tmp_path, TWO_DAYS, cache_kwargs={"data_files": data_files})

    assert len(list(tmp_path.glob("*.zarr"))) == 1


def test_schema_files_are_the_same_in_every_run(tmp_path: Path) -> None:
    # like the ones of two runs, these two are printed with different addresses
    for decode_times in [xr.coders.CFDatetimeCoder(), xr.coders.CFDatetimeCoder()]:
        kwargs = {"decode_times": decode_times}
        open_request(tmp_path, TWO_DAYS, open_dataset_kwargs=kwargs)

    assert len(list(tmp_path.glob("*.zarr"))) == 1


# time must hold the dates asked for, also when the data file has other ones

ALL_HOURS = [f"{hour:02}:00" for hour in range(24)]


@pytest.mark.parametrize("request_chunks", [{}, {"day": 1}])
@pytest.mark.parametrize("hours", [["00:00"], ["00:00", "12:00"], ALL_HOURS])
@pytest.mark.parametrize("days", [["15"], ["15", "16"]])
def test_time_holds_the_dates_asked_for(
    tmp_path: Path, days: list[str], hours: list[str], request_chunks: dict[str, int]
) -> None:
    request = {"day": days, "time": hours}

    ds = open_request(tmp_path, request, request_chunks=request_chunks)

    dates = pd.DatetimeIndex(
        [f"2002-01-{day}T{hour}" for day in days for hour in hours]
    )
    np.testing.assert_array_equal(np.atleast_1d(ds["time"]), dates)
    assert "step" not in ds.coords
    tp = ds["tp"].isel(latitude=0)
    np.testing.assert_array_equal(np.atleast_1d(tp), hours_of_january(dates))


@pytest.mark.parametrize(
    "request_chunks, hours",
    # a short first request chunk is filled with missing values
    [({}, [18, 30, 42]), ({"day": 1}, [np.nan, 18, 30, 42])],
)
def test_time_holds_the_dates_asked_for_where_the_dataset_starts(
    tmp_path: Path, request_chunks: dict[str, int], hours: list[float]
) -> None:
    # there is no precipitation for 1 January at 06:00
    request = {"day": ["01", "02"], "time": ["06:00", "18:00"]}

    ds = open_request(tmp_path, request, request_chunks=request_chunks)

    dates = ["2002-01-01T06", "2002-01-01T18", "2002-01-02T06", "2002-01-02T18"]
    np.testing.assert_array_equal(ds["time"], pd.DatetimeIndex(dates[-len(hours) :]))
    assert "step" not in ds.coords
    np.testing.assert_array_equal(ds["tp"].isel(latitude=0), hours)


# time is already the date asked for, or time + step isn't
@pytest.mark.parametrize(
    "client, request_, time, step",
    [
        # temperature: the step is 0
        (
            "cdsapi",
            {"day": ["15"], "time": ["00:00", "12:00"]},
            ["2002-01-15T00", "2002-01-15T12"],
            [0, 0],
        ),
        # an average of the Climate DT over an hour: time is the date asked for. The one
        #   of 02:00 is missing
        (
            "polytope",
            {"day": ["15"], "time": ["00:00", "01:00", "02:00"]},
            ["2002-01-15T00", "2002-01-15T01"],
            [1, 1],
        ),
        # an average over the hour that starts at the date asked for: the last one ends at
        #   03:00, and that date was not asked for
        (
            "cdsapi",
            {"day": ["15"], "time": ["00:00", "01:00", "02:00"]},
            ["2002-01-15T00", "2002-01-15T01", "2002-01-15T02"],
            [1, 1, 1],
        ),
        # a monthly mean by hour of day: midnight is the one of 2 January
        ("cdsapi", {"day": ["01"], "time": ["00:00"]}, ["2002-01-01T18"], [6]),
        # a forecast: time is when it started. The one of 12:00 is missing
        (
            "cdsapi",
            {"day": ["15"], "time": ["00:00", "12:00"], "step": [0, 12]},
            ["2002-01-15T00", "2002-01-15T00"],
            [0, 12],
        ),
    ],
)
def test_time_and_step_of_the_data_file_are_kept(
    tmp_path: Path,
    client: str,
    request_: dict[str, Any],
    time: list[str],
    step: list[int],
) -> None:
    def open_fields(path: str, **kwargs: Any) -> xr.Dataset:
        return fields_as_cfgrib(
            pd.DatetimeIndex(time), pd.to_timedelta(step, unit="h"), kwargs
        )

    ds = open_request(tmp_path, request_, open_fields, client=client)

    assert set(np.atleast_1d(ds["time"])) == set(pd.DatetimeIndex(time).values)
    assert set(np.atleast_1d(ds["step"])) == set(pd.to_timedelta(step, unit="h").values)


def open_without_valid_time(path: str, **kwargs: Any) -> xr.Dataset:
    if "time_dims" in kwargs:
        raise TypeError("cfgrib can't read hour 24")
    return open_precipitation(path, **kwargs)


def open_ignoring_the_options(path: str, **kwargs: Any) -> xr.Dataset:
    return open_precipitation(path)


def open_using_the_step(path: str, **kwargs: Any) -> xr.Dataset:
    ds = open_precipitation(path, **kwargs)
    return ds.assign_attrs(step=str(ds["step"].values))


@pytest.mark.parametrize(
    "open_dataset",
    [open_without_valid_time, open_ignoring_the_options, open_using_the_step],
)
def test_time_and_step_are_kept_if_the_file_does_not_open_by_valid_time(
    tmp_path: Path, open_dataset: Any
) -> None:
    ds = open_request(tmp_path, TWO_DAYS, open_dataset)

    assert ds["time"][0] == np.datetime64("2002-01-14T18")
    assert ds["step"] == np.timedelta64(6, "h")


def test_a_disk_error_leaves_no_schema_file_with_other_dates(tmp_path: Path) -> None:
    def open_with_disk_error(path: str, **kwargs: Any) -> xr.Dataset:
        if "time_dims" in kwargs:
            raise OSError("disk error")
        return open_precipitation(path, **kwargs)

    with pytest.raises(OSError, match="disk error"):
        open_request(tmp_path, TWO_DAYS, open_with_disk_error)

    assert list(tmp_path.glob("*.zarr")) == []


def test_backend_kwargs_can_be_none(tmp_path: Path) -> None:
    ds = open_request(tmp_path, TWO_DAYS, open_dataset_kwargs={"backend_kwargs": None})

    assert ds["time"][0] == np.datetime64("2002-01-15T00")


@pytest.mark.parametrize(
    "open_dataset_kwargs",
    [
        {"time_dims": ["time", "step"]},
        {"backend_kwargs": {"time_dims": ["time", "step"]}},
        # time_dims is an option of cfgrib: other engines fail on it
        {"engine": "h5netcdf"},
    ],
)
def test_the_user_can_have_time_and_step_of_the_data_file(
    tmp_path: Path, open_dataset_kwargs: dict[str, Any]
) -> None:
    ds = open_request(tmp_path, TWO_DAYS, open_dataset_kwargs=open_dataset_kwargs)

    assert ds["time"][0] == np.datetime64("2002-01-14T18")
    assert ds["step"] == np.timedelta64(6, "h")


# without merge_date_time there is one time per day, and the hours are in step
def test_without_merge_date_time_step_holds_the_hours(tmp_path: Path) -> None:
    def open_era5_land(path: str, **kwargs: Any) -> xr.Dataset:
        # ERA5-Land precipitation comes from one forecast a day, started at 00:00
        dates = read_dates(path)
        return fields_as_cfgrib(dates.normalize(), dates - dates.normalize(), kwargs)

    ds = open_request(
        tmp_path,
        {"day": ["15", "16"], "time": ["01:00", "02:00", "03:00"]},
        open_era5_land,
        request_chunks={"day": 1},
        request_chunker_kwargs={"merge_date_time": False},
    )

    days = pd.DatetimeIndex(["2002-01-15", "2002-01-16"])
    np.testing.assert_array_equal(ds["time"], days)
    np.testing.assert_array_equal(ds["step"], pd.to_timedelta([1, 2, 3], unit="h"))
    np.testing.assert_array_equal(
        ds["tp"].isel(latitude=0), [[337, 338, 339], [361, 362, 363]]
    )
