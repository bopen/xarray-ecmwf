import calendar
import logging
from typing import Any, ContextManager, Protocol

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)


class RequestClientProtocol(Protocol):
    def __init__(self, client_kwargs: dict[str, Any]) -> None: ...

    def submit_and_wait_on_result(self, request: dict[str, Any]) -> Any: ...

    def get_filename(self, result: Any) -> str: ...

    def download(self, result: Any, target: str | None = None) -> str: ...


class DatasetCacherProtocol(Protocol):
    def open_data_file_and_clean(
        self, request: dict[str, Any]
    ) -> ContextManager[xr.Dataset]: ...

    def cached_empty_dataset(
        self, request: dict[str, Any]
    ) -> ContextManager[xr.Dataset]: ...


class RequestChunkerProtocol(Protocol):
    time_dim: str

    def __init__(
        self, request: dict[str, Any], request_chunks: dict[str, Any]
    ) -> None: ...

    def get_request_dimensions(self) -> dict[str, list[Any]]: ...

    def get_coords_attrs_and_dtype(
        self, dataset_cacher: DatasetCacherProtocol, time_dim: str | None
    ) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], Any]: ...

    def get_variables(self) -> dict[str, "RequestChunkerProtocol"]: ...

    def get_chunks(self) -> dict[str, int | tuple[int, ...]]: ...

    def get_chunk_values(
        self, key: tuple[int | slice, ...], dataset_cacher: DatasetCacherProtocol
    ) -> np.typing.ArrayLike: ...


def build_chunks_header_requests(
    dim: str,
    request: dict[str, Any],
    request_chunks: dict[str, int],
    dtype: str = "int32",
) -> tuple[np.typing.NDArray[Any], int, list[tuple[int, dict[str, Any]]]]:
    chunk_requests = []
    request_chunks_dim = request_chunks.get(dim, len(request[dim]))
    istart = 0
    while istart < len(request[dim]):
        istop = min(istart + request_chunks_dim, len(request[dim]))
        indices = range(istart, istop)
        values = [request[dim][k] for k in indices]
        chunk_requests.append((istart, {dim: values}))
        istart += request_chunks_dim
    coord = np.array(request[dim], dtype=dtype)
    return coord, request_chunks_dim, chunk_requests


def build_chunk_date_requests(
    request: dict[str, Any], request_chunks: dict[str, int], sep: str = "/"
) -> tuple[np.typing.NDArray[np.datetime64], int, list[tuple[int, dict[str, Any]]]]:
    assert set(request_chunks).intersection(["month", "day", "year"]) <= {"day"}

    date_start_str, date_stop_str = request["date"][0].split(sep)
    date_stop = pd.to_datetime(date_stop_str)
    chunk_days = request_chunks.get("day", 1)
    timedelta_days = pd.Timedelta(f"{chunk_days}D")

    times: list[np.datetime64] = []
    chunk_requests: list[tuple[int, dict[str, Any]]] = []
    start = None

    for date in pd.date_range(date_start_str, date_stop_str):
        if "day" in request_chunks and (
            start is None or date - timedelta_days == start
        ):
            start, stop = (
                date,
                min(date + timedelta_days - pd.Timedelta(1, "D"), date_stop),
            )
            chunk_requests.append(
                (
                    len(times),
                    {"date": f"{start.date()}{sep}{stop.date()}"},
                )
            )

        for time in request["time"]:
            assert len(time) == 5
            try:
                datetime = np.datetime64(f"{date.date()}T{time}", "ns")
            except ValueError as ex:
                print(ex)
                break
            times.append(datetime)

    if len(chunk_requests) == 0:
        chunk_requests = [(0, {})]

    return np.array(times), len(request["time"]) * chunk_days, chunk_requests


def build_ymd_coordinates_request(
    request: dict[str, Any],
) -> np.typing.NDArray[np.datetime64]:
    times: list[np.datetime64] = []
    for year in request["year"]:
        assert len(year) == 4
        for month in request["month"]:
            assert len(month) == 2
            ndays = calendar.monthrange(int(year), int(month))[1]
            for day in request["day"]:
                assert len(day) == 2
                if int(day) > ndays:
                    break
                for time in request["time"]:
                    assert len(time) == 5
                    datetime = np.datetime64(f"{year}-{month}-{day}T{time}", "ns")
                    times.append(datetime)
    return np.array(times)


def build_chunk_ymd_month_requests(
    request: dict[str, Any], request_chunks: dict[str, int]
) -> tuple[
    np.typing.NDArray[np.datetime64],
    int | tuple[int, ...],
    list[tuple[int, dict[str, Any]]],
]:
    if request_chunks["month"] != 1:
        raise ValueError("split on month values != 1 not supported")

    datetimes: list[np.datetime64] = []
    chunk_requests = []
    chunks = []
    for year in request["year"]:
        assert len(year) == 4
        for month in request["month"]:
            chunk = 0
            assert len(month) == 2
            ndays = calendar.monthrange(int(year), int(month))[1]
            start = len(datetimes)
            days = []
            for day in request["day"]:
                assert len(day) == 2
                if int(day) > ndays:
                    break
                days.append(day)
                for time in request["time"]:
                    assert len(time) == 5
                    chunk += 1
                    datetime = np.datetime64(f"{year}-{month}-{day}T{time}", "ns")
                    datetimes.append(datetime)
            chunks.append(chunk)

            chunk_requests.append((start, {"year": year, "month": month, "day": days}))
    return np.array(datetimes), tuple(chunks), chunk_requests


def build_chunk_ymd_requests(
    request: dict[str, Any], request_chunks: dict[str, int]
) -> tuple[
    np.typing.NDArray[np.datetime64],
    int | tuple[int, ...],
    list[tuple[int, dict[str, Any]]],
]:
    time_chunk_keys = list(set(request_chunks).intersection(["month", "day", "year"]))
    if len(time_chunk_keys) == 0:
        time = build_ymd_coordinates_request(request)
        return time, len(time), [(0, {})]

    assert len(time_chunk_keys) == 1
    time_chunk_key = time_chunk_keys[0]
    assert time_chunk_key in set(["day", "month", "year"])  # this check is redundant

    if time_chunk_key == "month":
        out = build_chunk_ymd_month_requests(request, request_chunks)
    elif time_chunk_key == "day":
        out = build_chunk_ymd_day_requests(request, request_chunks)
    elif time_chunk_key == "year":
        out = build_chunk_ymd_year_requests(request, request_chunks)
    return out


def build_chunk_ymd_day_requests(
    request: dict[str, Any], request_chunks: dict[str, int]
) -> tuple[np.typing.NDArray[np.datetime64], int, list[tuple[int, dict[str, Any]]]]:
    if request_chunks["day"] != 1:
        raise ValueError("split on day values != 1 not supported")

    times: list[np.datetime64] = []
    chunk_requests = []
    for year in request["year"]:
        assert len(year) == 4
        for month in request["month"]:
            assert len(month) == 2
            for day in request["day"]:
                start = len(times)
                assert len(day) == 2
                for time in request["time"]:
                    assert len(time) == 5
                    try:
                        datetime = np.datetime64(f"{year}-{month}-{day}T{time}", "ns")
                    except ValueError:
                        break
                    times.append(datetime)
                else:
                    if request_chunks["day"] != 1:
                        raise ValueError("split on day values != 1 not supported")
                    chunk_requests.append(
                        (start, {"year": year, "month": month, "day": day})
                    )

    return np.array(times), len(request["time"]), chunk_requests


def build_chunk_ymd_year_requests(
    request: dict[str, Any], request_chunks: dict[str, int]
) -> tuple[
    np.typing.NDArray[np.datetime64],
    int | tuple[int, ...],
    list[tuple[int, dict[str, Any]]],
]:
    year_chunk_size = request_chunks["year"]
    if year_chunk_size < 1:
        raise ValueError("split on year values < 1 not supported")

    datetimes: list[np.datetime64] = []
    chunk_requests: list[tuple[int, dict[str, Any]]] = []
    chunks: list[int] = []
    years = request["year"]
    istart = 0
    while istart < len(years):
        istop = min(istart + year_chunk_size, len(years))
        year_values = years[istart:istop]
        start = len(datetimes)
        chunk = 0
        for year in year_values:
            assert len(year) == 4
            for month in request["month"]:
                assert len(month) == 2
                ndays = calendar.monthrange(int(year), int(month))[1]
                for day in request["day"]:
                    assert len(day) == 2
                    if int(day) > ndays:
                        break
                    for time in request["time"]:
                        assert len(time) == 5
                        chunk += 1
                        datetime = np.datetime64(f"{year}-{month}-{day}T{time}", "ns")
                        datetimes.append(datetime)
        chunks.append(chunk)
        chunk_requests.append((start, {"year": year_values}))
        istart += year_chunk_size
    return np.array(datetimes), tuple(chunks), chunk_requests


def trim_ymd_time_to_force_end_date(
    time: np.typing.NDArray[np.datetime64],
    time_chunk: int | tuple[int, ...],
    time_chunk_requests: list[tuple[int, dict[str, Any]]],
    force_end_date: str,
) -> tuple[
    np.typing.NDArray[np.datetime64],
    int | tuple[int, ...],
    list[tuple[int, dict[str, Any]]],
]:
    """Cut a year/month/day time coordinate at ``force_end_date``.

    ``build_chunk_ymd_requests`` builds every timestamp in the cartesian
    product, so the last year is a full set of months even when CDS has not
    published them yet. Timestamps after the cutoff are dropped, and the
    chunk sizes are resized so they still add up to the coordinate that
    remains. The cutoff is inclusive: a timestamp equal to
    ``force_end_date`` stays. A chunk that lies entirely past the cutoff
    is removed. A chunk that crosses it keeps the same CDS request and only
    its length changes.
    """
    if len(time) == 0:
        raise ValueError("cannot apply force_end_date to an empty time coordinate")

    end = pd.Timestamp(force_end_date).to_datetime64().astype("datetime64[ns]")
    cut = int(np.searchsorted(time, end, side="right"))
    if cut == 0:
        raise ValueError(
            f"end_date {force_end_date} is before the first timestamp {time[0]}"
        )
    if cut >= len(time):
        return time, time_chunk, time_chunk_requests

    starts = [start for start, _ in time_chunk_requests]
    new_requests: list[tuple[int, dict[str, Any]]] = []
    new_sizes: list[int] = []
    for index, (start, chunk_request) in enumerate(time_chunk_requests):
        if start >= cut:
            break
        next_start = starts[index + 1] if index + 1 < len(starts) else len(time)
        new_sizes.append(min(next_start, cut) - start)
        new_requests.append((start, chunk_request))

    trimmed = time[:cut]
    if isinstance(time_chunk, int) and all(size == time_chunk for size in new_sizes):
        return trimmed, time_chunk, new_requests
    if isinstance(time_chunk, int) and len(new_sizes) == 1:
        return trimmed, new_sizes[0], new_requests
    return trimmed, tuple(new_sizes), new_requests


def build_time_chunk_requests(
    request: dict[str, Any],
    request_chunks: dict[str, int],
    sep: str = "/",
    force_end_date: str | None = None,
) -> tuple[
    np.typing.NDArray[np.datetime64],
    int | tuple[int, ...],
    list[tuple[int, dict[str, Any]]],
]:
    # the dates must be in order, as in the data files: force_end_date cuts the last ones
    time_keys = {"year", "month", "day", "time"} & set(request)
    request = request | {key: sorted(request[key]) for key in time_keys}
    if "year" in request:
        time, time_chunk, time_chunk_requests = build_chunk_ymd_requests(
            request, request_chunks
        )
        if force_end_date is not None:
            time, time_chunk, time_chunk_requests = trim_ymd_time_to_force_end_date(
                time, time_chunk, time_chunk_requests, force_end_date
            )
    elif "date" in request:
        time, time_chunk, time_chunk_requests = build_chunk_date_requests(
            request, request_chunks, sep
        )
        if force_end_date is not None:
            msg = "forced_end_date param is ignored for date-interval requests."
            LOGGER.warning(msg)
    else:
        raise ValueError("request must contain either 'year' or 'date'")

    return time, time_chunk, time_chunk_requests


def build_request_dates(
    request: dict[str, Any], sep: str = "/"
) -> np.typing.NDArray[np.datetime64]:
    """Dates of the request of one chunk, that can have a string in place of a list."""
    lists = {key: [v] if isinstance(v, str) else v for key, v in request.items()}
    return build_time_chunk_requests(lists, {}, sep)[0]


def find_dates_in_file(
    da: xr.DataArray,
    time_dim: str,
    requested_dates: np.typing.NDArray[np.datetime64],
) -> np.typing.NDArray[np.datetime64]:
    """Return the requested date of each value in the data file."""
    size = da.sizes[time_dim]
    if time_dim in da.coords:
        # the file can have 06:00 when 00:00 was requested, e.g. in the ERA5 monthly
        #   means of precipitation: it counts as the last date requested before it
        position = np.searchsorted(requested_dates, da[time_dim], side="right") - 1
        if -1 not in position and len(set(position)) == size:
            return requested_dates[position]
    # the dates don't tell which ones were requested: go in order, if none is missing
    if size != len(requested_dates):
        raise ValueError(
            f"the {size} dates in the data file don't match the "
            f"{len(requested_dates)} dates requested"
        )
    LOGGER.warning("can't use the dates in the data file: its values are read in order")
    return requested_dates


def check_missing_dates(
    dates_to_read: np.typing.NDArray[np.datetime64],
    found_dates: np.typing.NDArray[np.datetime64],
    is_first_chunk: bool,
) -> None:
    """Raise an error if the data file lacks some of the dates to read.

    Those at the start of the first chunk stay NaN: the dataset starts later.
    """
    missing = np.setdiff1d(dates_to_read, found_dates)
    if is_first_chunk:
        missing = missing[missing > found_dates.min()]
    if missing.size > 0:
        raise ValueError(
            "the data file lacks these dates, they may not be available yet: "
            f"{np.array2string(missing.astype('datetime64[m]'), threshold=10)}"
        )
