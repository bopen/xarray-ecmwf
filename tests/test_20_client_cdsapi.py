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
    CdsapiRequestChunker,
    CdsapiRequestClient,
    log_job_timings,
    log_timings,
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


JOB_JSON = {
    "created": "2024-01-01T12:00:00",
    "started": "2024-01-01T12:00:30",
    "finished": "2024-01-01T12:01:15",
}


# the requests submitted to the fake ecmwf.datastores.Client, in order
@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []

    class FakeDatastoreClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def submit(self, dataset: str, request: dict[str, Any]) -> Any:
            requests.append(request)
            results = SimpleNamespace(
                location="https://example.com/data.grib",
                download=lambda target: target,
            )
            return SimpleNamespace(
                request_id="job-id", json=JOB_JSON, get_results=lambda: results
            )

    monkeypatch.setattr(
        "xarray_ecmwf.client_cdsapi.ecmwf.datastores.Client", FakeDatastoreClient
    )
    return requests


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
) -> xr.Dataset:
    return xr.open_dataset(
        request,  # type: ignore
        engine="ecmwf",
        request_chunks=request_chunks,
        request_client_class=MissingFirstStepClient,
        open_dataset=open_dataset,
        # keep the data files: a test reads the requests they hold
        cache_kwargs={"cache_folder": str(cache_folder), "data_files": "keep"},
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


def test_month_chunked_read_returns_requested_steps(tmp_path: Path) -> None:
    # month chunks have a tuple of chunk sizes
    ds = open_dummy_dataset(YMD_REQUEST, {"month": 1}, tmp_path)

    res = ds["dummy"].isel(latitude=0, longitude=0).values

    # 1950-02-01 is 744 hours after 1950-01-01
    expected = [np.nan, 1, 2, 24, 25, 26, 744, 745, 746, 768, 769, 770]
    assert np.array_equal(res, expected, equal_nan=True)


def test_submit_adds_grib_format_only_when_unset(
    submitted: list[dict[str, Any]],
) -> None:
    client = CdsapiRequestClient()

    client.submit_and_wait_on_result({"dataset": "dummy", "variable": ["x"]})
    client.submit_and_wait_on_result(
        {"dataset": "dummy", "variable": ["x"], "format": "netcdf"}
    )

    assert [request["format"] for request in submitted] == ["grib", "netcdf"]


def test_submit_logs_timings_and_returns_results(
    submitted: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="xarray_ecmwf.client_cdsapi"):
        result = CdsapiRequestClient().submit_and_wait_on_result({"dataset": "dummy"})
    assert "job-id served from a CDS job" in caplog.text
    assert result.download("target.grib") == "target.grib"


def test_log_job_timings(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="xarray_ecmwf.client_cdsapi"):
        log_job_timings("job-id", JOB_JSON, 100)
        # served from the CDS cache: no started/finished
        log_job_timings("cached-id", {"created": JOB_JSON["created"]}, 2)
    job_message, cached_message = caplog.messages
    assert job_message == (
        "CDS request job-id served from a CDS job, timings: {'queue_seconds': 30.0, "
        "'processing_seconds': 45.0, 'polling_lag_seconds': 25.0}"
    )
    assert cached_message == (
        "CDS request cached-id served from the CDS cache, timings: "
        "{'queue_seconds': 0.0, 'processing_seconds': 0.0, 'polling_lag_seconds': 2.0}"
    )


class UnreadableRemote:
    request_id = "unreadable-id"

    @property
    def json(self) -> dict[str, Any]:
        raise RuntimeError("CDS unreachable")


def test_log_timings(caplog: pytest.LogCaptureFixture) -> None:
    logger = "xarray_ecmwf.client_cdsapi"
    # INFO disabled: the job json is not read, so no warning either
    with caplog.at_level(logging.WARNING, logger=logger):
        log_timings(UnreadableRemote(), 100)  # type: ignore[arg-type]
    assert caplog.records == []

    remote = SimpleNamespace(request_id="job-id", json=JOB_JSON)
    with caplog.at_level(logging.INFO, logger=logger):
        # an unreadable job json must not fail the download
        log_timings(UnreadableRemote(), 100)  # type: ignore[arg-type]
        log_timings(remote, 100)  # type: ignore[arg-type]
    unreadable_record, timings_record = caplog.records
    assert unreadable_record.levelno == logging.WARNING
    assert unreadable_record.getMessage() == "cannot read CDS request unreadable-id job"
    assert timings_record.levelno == logging.INFO
    assert timings_record.getMessage().startswith(
        "CDS request job-id served from a CDS job, timings: "
    )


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
