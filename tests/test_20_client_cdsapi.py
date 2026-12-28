import contextlib
import datetime
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xarray_ecmwf.client_cdsapi import (
    LOGGER,
    CdsapiRequestChunker,
    CdsapiRequestClient,
    log_job_timings,
)

# CDS can return fewer time steps than requested for the first request of a
# dataset: ERA5-Land hourly has no 1950-01-01 00:00. xarray-ecmwf must return
# NaN for the missing step and the right value for every other step.
DATE_REQUEST = {
    "dataset": "dummy-dataset",
    "variable": ["dummy_variable"],
    "date": ["1950-01-01/1950-01-04"],
    "time": ["00:00", "01:00", "02:00"],
}
YMD_REQUEST = {
    "dataset": "dummy-dataset",
    "variable": ["dummy_variable"],
    "year": ["1950"],
    "month": ["01", "02"],
    "day": ["01", "02"],
    "time": ["00:00", "01:00", "02:00"],
}
# the first step of the fake dataset, like ERA5-Land
DATASET_START = pd.Timestamp("1950-01-01 01:00")
# the value of the first requested hour is missing
EXPECTED = np.array([np.nan, 1, 2, 24, 25, 26, 48, 49, 50, 72, 73, 74])


# the request itself is the result, downloaded as JSON
class MissingFirstStepClient:
    def __init__(self, client_kwargs: dict[str, Any]) -> None:
        pass

    def submit_and_wait_on_result(self, request: dict[str, Any]) -> Any:
        return request

    def get_filename(self, result: Any) -> str:
        return hashlib.md5(str(result).encode("utf-8")).hexdigest() + ".json"

    def download(self, result: Any, target: str | None = None) -> str:
        assert target is not None
        Path(target).write_text(json.dumps(result))
        return target


def as_list(value: str | list[str]) -> list[str]:
    return [value] if isinstance(value, str) else value


# one field per hour, the value is the hours since 1950-01-01 00:00
def open_missing_first_step(path: str, **kwargs: Any) -> xr.Dataset:
    request = json.loads(Path(path).read_text())
    if "date" in request:
        start, stop = as_list(request["date"])[0].split("/")
        days = pd.date_range(start, stop, freq="D")
    else:
        days = pd.DatetimeIndex(
            [
                f"{year}-{month}-{day}"
                for year in as_list(request["year"])
                for month in as_list(request["month"])
                for day in as_list(request["day"])
            ]
        )
    time = pd.DatetimeIndex(
        [f"{day:%Y-%m-%d} {hour}" for day in days for hour in request["time"]]
    )
    time = time[time >= DATASET_START]
    hours = (time - pd.Timestamp("1950-01-01")) / pd.Timedelta("1h")
    values = np.broadcast_to(hours.to_numpy()[:, None, None], (len(time), 2, 3))
    return xr.Dataset(
        {"dummy": (("time", "latitude", "longitude"), values)},
        coords={"time": time, "latitude": [10.0, 0.0], "longitude": [0.0, 1.0, 2.0]},
    )


EXPERIMENTS = ["ssp1-2.6", "ssp3-7.0"]


# as open_missing_first_step, plus 1000 per experiment to tell them apart
def open_experiment(path: str, **kwargs: Any) -> xr.Dataset:
    (experiment,) = as_list(json.loads(Path(path).read_text())["experiment"])
    return open_missing_first_step(path) + 1000 * EXPERIMENTS.index(experiment)


def open_dummy_dataset(
    request: dict[str, Any],
    request_chunks: dict[str, int],
    cache_folder: Path,
    open_dataset: Any = open_missing_first_step,
    force_end_date: str | None = None,
) -> xr.Dataset:
    return xr.open_dataset(
        request,
        engine="ecmwf",
        request_chunks=request_chunks,
        request_client_class=MissingFirstStepClient,
        open_dataset=open_dataset,
        # keep the data files: a test reads the requests they hold
        cache_kwargs={"cache_folder": str(cache_folder), "data_files": "keep"},
        request_chunker_kwargs={"force_end_date": force_end_date},
        chunks={},
    )


@pytest.mark.parametrize(
    "time_key",
    [
        slice(0, 6),  # the whole first chunk
        slice(1, 6),  # first chunk, starting after the missing step
        slice(0, 4),  # first chunk, stopping before its end
        4,  # a single step
    ],
)
def test_first_chunk_read_returns_requested_steps(
    tmp_path: Path, time_key: int | slice
) -> None:
    ds = open_dummy_dataset(DATE_REQUEST, {"day": 2}, tmp_path)

    res = ds["dummy"].isel(time=time_key, latitude=0, longitude=0).values

    assert np.array_equal(res, EXPECTED[time_key], equal_nan=True)


def test_shifted_read_returns_next_step_values(tmp_path: Path) -> None:
    ds = open_dummy_dataset(DATE_REQUEST, {"day": 2}, tmp_path)
    # dask turns the lazy shift into a read of the first chunk starting at index 1
    da = ds["dummy"].shift(time=-1).isel(time=slice(None, -1))

    res = da.isel(latitude=0, longitude=0).values

    assert np.array_equal(res, EXPECTED[1:], equal_nan=True)


# force_end_date cuts the first chunk but not its request: the data file has the later dates
#   too, so it can be as long as the chunk even if its first date is missing
@pytest.mark.parametrize("request_chunks", [{}, {"year": 1}, {"month": 1}])
@pytest.mark.parametrize(
    "force_end_date, expected",
    [
        ("1950-01-03", [np.nan, 24, 48]),
        # the only date left is the missing one
        ("1950-01-01", [np.nan]),
    ],
)
def test_force_end_date_keeps_the_first_date_missing(
    tmp_path: Path,
    request_chunks: dict[str, int],
    force_end_date: str,
    expected: list[float],
) -> None:
    days = ["01", "02", "03", "04"]
    request = YMD_REQUEST | {"month": ["01"], "day": days, "time": ["00:00"]}

    ds = open_dummy_dataset(
        request, request_chunks, tmp_path, force_end_date=force_end_date
    )

    res = ds["dummy"].isel(latitude=0, longitude=0).values
    assert np.array_equal(res, expected, equal_nan=True)


def open_until_3_january(path: str, **kwargs: Any) -> xr.Dataset:
    return open_missing_first_step(path).sel(time=slice("1950-01-03"))


# as ERA5 monthly means of precipitation, that have 06:00 when you ask for 00:00
def open_6_hours_later(path: str, **kwargs: Any) -> xr.Dataset:
    ds = open_missing_first_step(path)
    return ds.assign_coords(time=ds["time"] + np.timedelta64(6, "h"))


# these have all their first dates: nothing must be added before them
@pytest.mark.parametrize(
    "open_dataset, months, force_end_date, expected",
    [
        # the last dates are missing, e.g. not published yet
        (open_until_3_january, ["01"], "1950-01-03", [24, 48]),
        # the data file has other dates than the ones asked for
        (open_6_hours_later, ["01"], "1950-01-03", [24, 48]),
        # January comes before the first date of the first chunk, but it's another chunk
        (open_missing_first_step, ["02", "01"], "1950-02-28", [768, 792, 24, 48]),
    ],
)
def test_force_end_date_adds_no_missing_date(
    tmp_path: Path,
    open_dataset: Any,
    months: list[str],
    force_end_date: str,
    expected: list[float],
) -> None:
    request = YMD_REQUEST | {"month": months, "day": ["02", "03"], "time": ["00:00"]}

    ds = open_dummy_dataset(
        request, {"month": 1}, tmp_path, open_dataset, force_end_date=force_end_date
    )

    res = ds["dummy"].isel(latitude=0, longitude=0).values
    assert np.array_equal(res, expected)


def test_month_chunked_read_returns_requested_steps(tmp_path: Path) -> None:
    # month chunks have a tuple of chunk sizes
    ds = open_dummy_dataset(YMD_REQUEST, {"month": 1}, tmp_path)

    res = ds["dummy"].isel(latitude=0, longitude=0).values

    # 1950-02-01 is 744 hours after 1950-01-01
    expected = [np.nan, 1, 2, 24, 25, 26, 744, 745, 746, 768, 769, 770]
    assert np.array_equal(res, expected, equal_nan=True)


def test_submit_adds_grib_format_only_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeDatastoreClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def submit(self, dataset: str, request: dict[str, Any]) -> Any:
            captured["request"] = request
            return SimpleNamespace(request_id="job-id", get_results=lambda: None)

    monkeypatch.setattr(
        "xarray_ecmwf.client_cdsapi.ecmwf.datastores.Client",
        FakeDatastoreClient,
    )
    client = CdsapiRequestClient({})

    client.submit_and_wait_on_result({"dataset": "dummy", "variable": ["x"]})
    assert captured["request"]["format"] == "grib"

    client.submit_and_wait_on_result(
        {"dataset": "dummy", "variable": ["x"], "format": "netcdf"}
    )
    assert captured["request"]["format"] == "netcdf"


def test_log_job_timings_logs_info(caplog: pytest.LogCaptureFixture) -> None:
    created = datetime.datetime(2024, 1, 1, 12, 0, 0)
    remote: Any = SimpleNamespace(
        request_id="job-id", created_at=created, started_at=created, finished_at=created
    )

    with caplog.at_level(logging.INFO, logger=LOGGER.name):
        log_job_timings(remote, 1)

    assert caplog.records[0].levelno == logging.INFO


def test_log_job_timings_warns_when_timings_unreadable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # no timestamps: reading them raises AttributeError
    remote: Any = SimpleNamespace(request_id="job-id")

    with caplog.at_level(logging.INFO, logger=LOGGER.name):
        log_job_timings(remote, 1)

    assert caplog.records[0].levelno == logging.WARNING


def test_ensure_dimensions_values_order_realigns_descending_pressure() -> None:
    chunker = CdsapiRequestChunker(
        {
            "dataset": "dummy-dataset",
            "variable": ["dummy_variable"],
            "pressure_level": ["1", "2"],
            "year": ["2010"],
            "month": ["01"],
            "day": ["01"],
            "time": ["00:00"],
        },
        {"pressure_level": 2},
    )
    chunker.compute_chunked_request_coords()
    da = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("isobaricInhPa", "x"),
        coords={"isobaricInhPa": [2, 1]},
    )

    aligned = chunker.ensure_dimensions_values_order(da)

    assert list(aligned.isobaricInhPa.values) == [1, 2]
    assert np.array_equal(aligned.values, np.array([[3.0, 4.0], [1.0, 2.0]]))


def test_experiment_chunks_request_one_experiment_each(tmp_path: Path) -> None:
    request = DATE_REQUEST | {"experiment": EXPERIMENTS}
    ds = open_dummy_dataset(
        request, {"day": 2, "experiment": 1}, tmp_path, open_experiment
    )

    res = ds["dummy"].isel(latitude=0, longitude=0)

    assert res.dims == ("experiment", "time")
    assert list(res["experiment"].values) == EXPERIMENTS
    assert res["experiment"].dtype == object
    expected = np.stack([EXPECTED, EXPECTED + 1000])
    assert np.array_equal(res.values, expected, equal_nan=True)
    # the client downloads each request as JSON: each names a single experiment
    requests = [json.loads(path.read_text()) for path in tmp_path.glob("*.json")]
    assert {len(request["experiment"]) for request in requests} == {1}


def test_dims_follow_the_data_not_the_list_of_coordinates() -> None:
    sample = xr.Dataset(
        {"dummy": (("latitude", "longitude"), np.zeros((2, 3)))},
        coords={"longitude": [0.0, 1.0, 2.0], "latitude": [10.0, 0.0]},
    )
    dataset_cacher: Any = SimpleNamespace(
        cached_empty_dataset=lambda request: contextlib.nullcontext(sample)
    )
    chunker = CdsapiRequestChunker({"variable": ["dummy"]}, {})

    _, coords, *_ = chunker.get_coords_attrs_and_dtype(dataset_cacher)

    assert list(coords) == ["latitude", "longitude"]
