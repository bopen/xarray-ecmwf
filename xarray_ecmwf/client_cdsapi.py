import bisect
import logging
import time
from typing import Any

import attrs
import ecmwf.datastores
import numpy as np
import xarray as xr

from . import client_common

LOGGER = logging.getLogger(__name__)

DIMS_ORDER = (
    "experiment",
    "valid_time",
    "time",
    "step",
    "isobaricInhPa",
    "number",
    "values",
)


def log_job_timings(remote: ecmwf.datastores.Remote, wall_seconds: float) -> None:
    """Log the seconds a CDS job spent queued, processing and waiting to be polled.

    A job served from the CDS cache does no work, so it counts as started and
    finished when created (zero queue/processing).
    """
    # the timings cost GETs: skip them when nobody reads the log line
    if not LOGGER.isEnabledFor(logging.INFO):
        return
    # timings are diagnostics only, so failing to read them must not fail the download
    try:
        created, started, finished = (
            remote.created_at,
            remote.started_at,
            remote.finished_at,
        )
    except Exception:
        LOGGER.warning(
            "cannot read CDS request %s timings", remote.request_id, exc_info=True
        )
        return
    # a job served from the CDS cache has no started/finished
    served_from_cache = finished is None
    started = started or created
    finished = finished or created
    seconds = {
        "queue_seconds": (started - created).total_seconds(),
        "processing_seconds": (finished - started).total_seconds(),
        "polling_lag_seconds": wall_seconds - (finished - created).total_seconds(),
    }
    source = "the CDS cache" if served_from_cache else "a CDS job"
    LOGGER.info(
        "CDS request %s served from %s, timings: %s", remote.request_id, source, seconds
    )


@attrs.define
class CdsapiRequestClient:
    client_kwargs: dict[str, Any]

    def submit_and_wait_on_result(self, request: dict[str, Any]) -> Any:
        request = request.copy()
        dataset = request.pop("dataset")
        client = ecmwf.datastores.Client(**self.client_kwargs)
        # CDS daily-statistics datasets only serve NetCDF; keep legacy GRIB
        # default only when the request does not already pick a format.
        if "format" not in request and "data_format" not in request:
            request = request | {"format": "grib"}
        start = time.perf_counter()
        remote = client.submit(dataset, request)
        results = remote.get_results()
        log_job_timings(remote, time.perf_counter() - start)
        return results

    def get_filename(self, result: Any) -> str:
        return result.location.split("/")[-1]  # type: ignore

    def download(self, result: Any, target: str | None = None) -> str:
        return result.download(target)  # type: ignore


SUPPORTED_REQUEST_DIMENSIONS = [
    "date",
    "year",
    "month",
    "day",
    "time",
    "number",
    "leadtime_hour",
    "step",
    "pressure_level",
    "levelist",
    "experiment",
]


def find_dates_in_file(
    da: xr.DataArray,
    time_dim: str,
    requested_dates: np.typing.NDArray[np.datetime64],
) -> np.typing.NDArray[np.datetime64]:
    """Return the requested date of each value in the data file."""
    size = da.sizes[time_dim]
    position = np.full(size, -1)
    if time_dim in da.coords:
        # the file can have 06:00 when 00:00 was requested, e.g. in the ERA5 monthly
        #   means of precipitation: it counts as the last date requested before it
        dates = da[time_dim].values
        position = np.searchsorted(requested_dates, dates, side="right") - 1
    if -1 in position or len(set(position)) < size:
        # the dates in the file don't tell which ones were requested
        if size != len(requested_dates):
            raise ValueError(
                f"the {size} dates in the data file don't match the "
                f"{len(requested_dates)} dates requested"
            )
        position = np.arange(size)
    return requested_dates[position]


def check_missing_dates(
    dates_to_read: np.typing.NDArray[np.datetime64],
    found_dates: np.typing.NDArray[np.datetime64],
    is_first_chunk: bool,
) -> None:
    """Raise an error if the data file lacks some of the dates to read.

    Not for the ones at the start of the first chunk: the dataset starts later.
    """
    missing = np.setdiff1d(dates_to_read, found_dates)
    if is_first_chunk:
        missing = missing[missing > found_dates.min()]
    if missing.size > 0:
        names = np.datetime_as_string(missing, unit="m")
        raise ValueError(
            "the data file lacks these dates, they may not be available yet: "
            f"{np.array2string(names, threshold=10)}"
        )


@attrs.define(slots=False)
class CdsapiRequestChunker:
    request: dict[str, Any]
    request_chunks: dict[str, Any]
    merge_date_time: bool = True
    time_sep: str = "/"
    force_end_date: str | None = None

    def get_request_dimensions(self) -> dict[str, list[Any]]:
        request_dimensions: dict[str, list[Any]] = {}
        for dim in SUPPORTED_REQUEST_DIMENSIONS:
            if dim not in self.request:
                continue
            if not isinstance(self.request[dim], list):
                continue
            request_dimensions[dim] = self.request[dim]
        return request_dimensions

    def get_chunks(self) -> dict[str, int | tuple[int, ...]]:
        return self.chunks

    def maybe_update_coords_and_chunk_info(
        self,
        request_coord_name: str,
        coord_name: str,
        indexer_kwargs: dict["str", Any] = {},
        dtype: str = "int32",
    ) -> None:
        if request_coord_name in self.request_chunks:
            if isinstance(self.request.get(request_coord_name), list):
                (
                    coord,
                    coord_chunk,
                    coord_chunk_request,
                ) = client_common.build_chunks_header_requests(
                    request_coord_name, self.request, self.request_chunks, dtype=dtype
                )
                self.chunks[coord_name] = coord_chunk
                self.chunk_requests[coord_name] = coord_chunk_request
                if coord_name == "step":
                    self.chunked_coords[coord_name] = xr.IndexVariable(
                        "step",
                        coord * np.timedelta64(3600000000000, "ns"),
                        **indexer_kwargs,
                    )
                else:
                    self.chunked_coords[coord_name] = xr.IndexVariable(
                        coord_name, coord, {}
                    )
        return

    def compute_chunked_request_coords(self, time_dim: str = "time") -> dict[str, Any]:
        self.time_dim = time_dim
        self.chunks = {}
        self.chunk_requests = {}
        self.chunked_coords = {}

        if "time" in self.request:
            if (
                isinstance(self.request.get("date"), list)
                or isinstance(self.request.get("year"), list)
                or isinstance(self.request.get("month"), list)
                or isinstance(self.request.get("day"), list)
            ):
                override_time = {}
                if self.merge_date_time is False:
                    override_time["time"] = ["00:00"]
                (
                    time,
                    time_chunk,
                    time_chunk_requests,
                ) = client_common.build_time_chunk_requests(
                    self.request | override_time,
                    self.request_chunks,
                    self.time_sep,
                    force_end_date=self.force_end_date,
                )
                if len(time_chunk_requests) > 1 or (
                    self.force_end_date is not None and "year" in self.request
                ):
                    self.chunks[self.time_dim] = time_chunk
                    self.chunk_requests[self.time_dim] = time_chunk_requests
                    self.chunked_coords[self.time_dim] = xr.IndexVariable(
                        self.time_dim, time, {}
                    )
        self.maybe_update_coords_and_chunk_info("leadtime_hour", "step")
        self.maybe_update_coords_and_chunk_info("step", "step")
        self.maybe_update_coords_and_chunk_info(
            "pressure_level", "isobaricInhPa", indexer_kwargs={"units": "hPa"}
        )
        self.maybe_update_coords_and_chunk_info(
            "levelist", "isobaricInhPa", indexer_kwargs={"units": "hPa"}
        )
        # Polytope accepts one experiment per request, so configs chunk it by 1.
        # object, not "<U": zarr v3 stores it as its specified "string" type.
        self.maybe_update_coords_and_chunk_info(
            "experiment", "experiment", dtype="object"
        )
        # `number` is last because some CDS datasets do not allow to select
        # ensemble members in the request and always return all of them.
        # In this case we set the dimension in `get_coords_attrs_and_dtype`
        self.maybe_update_coords_and_chunk_info(
            "number",
            "number",
            dtype="int64",
        )
        return self.chunked_coords.copy()

    def get_coords_attrs_and_dtype(
        self, dataset_cacher: client_common.DatasetCacherProtocol, time_dim: str | None
    ) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], Any]:
        self.compute_chunked_request_coords(time_dim or "time")
        sample_request = self.first_chunk_request()
        with dataset_cacher.cached_empty_dataset(sample_request) as sample_ds:
            # the dates have different names in the data files:
            #   - GRIB: time and valid_time
            #   - forecasts in NetCDF: forecast_reference_time and valid_time
            #   - ERA5 in NetCDF: only valid_time, so the dataset uses this name too
            names = {"time", "forecast_reference_time", "valid_time"}
            if time_dim is None and names & set(sample_ds.coords) == {"valid_time"}:
                self.compute_chunked_request_coords("valid_time")
            da = list(sample_ds.data_vars.values())[0]
            coords: dict[str, Any] = {}
            # ensure order
            for name in DIMS_ORDER:
                if name in self.chunked_coords:
                    coords[name] = self.chunked_coords[name]
                elif name in da.dims:
                    assert isinstance(name, str)
                    coords[name] = da.coords[name]
            for name in da.dims:  # type: ignore
                if name not in coords and name in da.coords:
                    assert isinstance(name, str)
                    coords[name] = da.coords[name]
            self.dims = list(coords)
            return str(da.name), coords, sample_ds.attrs, da.attrs, da.dtype

    def get_variables(self) -> dict[str, "CdsapiRequestChunker"]:
        if "variable" in self.request:
            param = "variable"
        elif "param" in self.request:
            param = "param"
        else:
            raise ValueError(f"'variable' parameter not found in {list(self.request)}")
        retval = {}
        for name in self.request[param]:
            var_request = self.request | {param: [name]}
            retval[name] = CdsapiRequestChunker(**vars(self) | {"request": var_request})
        return retval

    def build_requests(self, chunk_requests: dict[str, Any]) -> dict[str, Any]:
        request = self.request.copy()
        request.update(**chunk_requests)
        return request

    def find_chunk_index(self, dim: str, key: int) -> int:
        if key is not None:
            start_chunks = [chunk[0] for chunk in self.chunk_requests[dim]]
            # to check
            index = bisect.bisect(start_chunks, key) - 1
        else:
            index = 0
        return index

    def first_chunk_request(self) -> dict[str, Any]:
        request = self.request.copy()
        for chunks in self.chunk_requests.values():
            request.update(**chunks[0][1])
        return request

    def get_chunk_requests(
        self,
        key: tuple[int | slice, ...],
    ) -> tuple[dict[str, Any], dict[str, int | slice], dict[str, int]]:
        # XXX: only support `key` that access exactly one chunk
        assert len(key) == len(self.dims)
        chunks_key = {}
        for name, k in zip(self.dims, key):
            if name in self.chunk_requests:
                chunks_key[name] = k

        chunks_requests: dict[str, Any] = {}
        selection = dict(zip(self.dims, key))
        indices = {}
        for dim, request_key in chunks_key.items():
            if isinstance(request_key, slice):
                chunk_index = self.find_chunk_index(dim, request_key.start)
                start_chunk = self.chunk_requests[dim][chunk_index][0]
                chunks_requests.update(**self.chunk_requests[dim][chunk_index][1])
                # compute relative index
                if request_key.start is None:
                    start = None
                else:
                    start = request_key.start - start_chunk
                if request_key.stop is None:
                    stop = None
                else:
                    stop = request_key.stop - start_chunk
                selection[dim] = slice(start, stop, request_key.step)

            elif isinstance(request_key, int):
                chunk_index = self.find_chunk_index(dim, request_key)
                start_chunk = self.chunk_requests[dim][chunk_index][0]
                chunks_requests.update(**self.chunk_requests[dim][chunk_index][1])
                selection[dim] = request_key - start_chunk
            else:
                raise ValueError(f"key type {type(request_key)} not supported")
            indices[dim] = chunk_index

        field_request = self.build_requests(chunks_requests)
        return field_request, selection, indices

    def ensure_dims_order(self, da: xr.DataArray) -> xr.DataArray:
        dims: list[str] = []
        for dim in self.dims:
            if dim in da.dims:
                dims.append(dim)
        return da.transpose(*dims)

    def add_missing_dims_from_schema(self, da: xr.DataArray) -> xr.DataArray:
        axis: list[int] = []
        dims: list[str] = []
        for ax, dim in enumerate(self.dims):
            if dim not in da.dims:
                axis.append(ax)
                dims.append(dim)
        return da.expand_dims(dims, axis=axis)

    def match_values_by_date(
        self,
        da: xr.DataArray,
        request: dict[str, Any],
        selection: dict[str, int | slice],
        indices: dict[str, int],
    ) -> xr.DataArray:
        """Put each value under its own date, as the data file can lack some dates.

        At the start of the first chunk they get NaN: the dataset starts later, so
        they will never exist. Any other missing date is an error, if it is read.
        """
        if self.time_dim not in indices:
            return da

        if not self.merge_date_time:
            request = request | {"time": ["00:00"]}
        # force_end_date doesn't cut the request, so these can be more than the chunk
        requested_dates = client_common.build_request_dates(request, self.time_sep)
        found_dates = find_dates_in_file(da, self.time_dim, requested_dates)

        time_chunk_index = indices[self.time_dim]
        chunks = self.chunk_requests[self.time_dim]
        start = chunks[time_chunk_index][0]
        # a chunk ends where the next one starts
        is_last = time_chunk_index + 1 == len(chunks)
        stop = None if is_last else chunks[time_chunk_index + 1][0]
        chunk_dates = self.chunked_coords[self.time_dim].values[start:stop]
        check_missing_dates(
            chunk_dates[selection[self.time_dim]],
            found_dates,
            is_first_chunk=time_chunk_index == 0,
        )
        da = da.assign_coords({self.time_dim: found_dates})
        return da.reindex({self.time_dim: chunk_dates})

    def ensure_dimensions_values_order(self, da: xr.DataArray) -> xr.DataArray:
        for dim, dim_index in self.chunked_coords.items():
            if dim in da.dims:
                desired_order = [v for v in dim_index.values if v in da[dim]]
                # Same-size only: skip dims when the chunk lacks some request labels.
                if len(desired_order) != da.sizes[dim] or len(desired_order) == 0:
                    continue
                da = da.reindex({dim: desired_order})
        return da

    def get_chunk_values(
        self,
        key: tuple[int | slice, ...],
        dataset_cacher: client_common.DatasetCacherProtocol,
    ) -> np.typing.ArrayLike:
        field_request, selection, indices = self.get_chunk_requests(key)
        with dataset_cacher.open_data_file_and_clean(field_request) as ds:
            da = list(ds.data_vars.values())[0]
            da = self.ensure_dims_order(da)
            da = self.add_missing_dims_from_schema(da)
            da = self.match_values_by_date(da, field_request, selection, indices)
            da = self.ensure_dimensions_values_order(da)
            return da.isel(selection).values
