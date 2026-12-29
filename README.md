Xarray backend to map an ECMWF style request to a service onto an Xarray Dataset

This Open Source project is build by B-Open - https://www.bopen.eu

## Features and limitations

xarray-ecmwf is a Python library and [Xarray](https://docs.xarray.dev) backend with the following functionalities:

- opens an ECMWF style request as a Xarray Dataset connected to the remote services
  - the [Climate Data Store](https://cds.climate.copernicus.eu) via [ecmwf-datastores-client](https://github.com/ecmwf/ecmwf-datastores-client): ERA5, Seasonal forecasts
  - the [Atmospheric Data Store](https://ads.atmosphere.copernicus.eu) via ecmwf-datastores-client
  - the [ECMWF Open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) via [ecmwf-opendata](https://github.com/ecmwf/ecmwf-opendata): High resolution forecasts, ensemble forecast
- allows lazy loading the data and well integrated with [Dask](https://www.dask.org) and [Dask.distributed](https://distributed.dask.org)
- allows chunking the input request according to a configurable splitting strategy. Allowed strategies:
  - by N years
  - by one month
  - by one day
- supports requests returning a single GRIB file, via [cfgrib](https://github.com/ecmwf/cfgrib)

## Usage

```python
>>> import xarray as xr
>>> request = {
...     "dataset": "reanalysis-era5-single-levels",
...     "product_type": "reanalysis",
...     "variable": ["2m_temperature"],
...     "year": ["2002"],
...     "month": ["01"],
...     "day": ["15"],
...     "time": ["00:00", "12:00"],
... }
>>> ds = xr.open_dataset(request, engine="ecmwf")
>>> ds
<xarray.Dataset>
Dimensions:     (time: 2, latitude: 721, longitude: 1440)
Coordinates:
    number      int64 ...
  * time        (time) datetime64[ns] 2002-01-15 2002-01-15T12:00:00
    surface     float64 ...
  * latitude    (latitude) float64 90.0 89.75 89.5 89.25 ... -89.5 -89.75 -90.0
  * longitude   (longitude) float64 0.0 0.25 0.5 0.75 ... 359.2 359.5 359.8
Data variables:
    t2m         (time, latitude, longitude) float32 ...
Attributes:
    GRIB_edition:            1
    GRIB_centre:             ecmf
    GRIB_centreDescription:  European Centre for Medium-Range Weather Forecasts
    GRIB_subCentre:          0
    Conventions:             CF-1.7
    institution:             European Centre for Medium-Range Weather Forecasts
    history:                 ...

```

## Cache options

xarray-ecmwf keeps two kinds of files in its cache folder:

| | What they are | Kept between runs |
|---|---|---|
| **data files** | what comes from the data provider: GRIB, NetCDF or whatever the client writes | with `data_files: keep` |
| **schema files** | metadata-only `.zarr` files, one per variable and way of opening it (`open_dataset_kwargs` and the name of the `open_dataset` function), that give the dataset its coordinates, attributes and dtype | always |

```python
>>> ds = xr.open_dataset(
...     request,
...     engine="ecmwf",
...     cache_kwargs={
...         "cache_folder": "./.xarray-ecmwf-cache",  # the default
...         "data_files": "delete",  # the default, or "keep" or "refresh"
...     },
... )  # doctest: +SKIP

```

`data_files` says what to do with the data files:

- `keep`: keep them in the cache folder and reuse them;
- `delete`, the default: every read downloads its own copy and deletes it after the read;
- `refresh`: every read downloads its data file again and puts it in the cache folder in place of the old one. Later runs with `keep` reuse the new files.

A data file is never changed once saved: `abc.grib` is a link to the current file, e.g. `abc-1a2b3c4d.grib`, and `refresh` points it to a new one. To delete a data file by hand, delete the file the link points to, e.g. `abc-1a2b3c4d.grib`: the next read downloads it again and fixes the link.

## `force_end_date`

Pass `force_end_date` in `request_chunker_kwargs`. The keyword uses underscores.

For a request built from `year`, `month`, `day`, and `time`, the time coordinate is every combination of those lists. Timestamps after `force_end_date` are dropped. A timestamp equal to it stays. The dataset coordinate ends at the last remaining timestamp, also when only one chunk is left. With a monthly series on day `01` and `force_end_date` `1950-08-17`, the last time is `1950-08-01`.

```python
>>> ds = xr.open_dataset(
...     request,
...     engine="ecmwf",
...     request_chunks={"year": 1},
...     request_chunker_kwargs={"force_end_date": "1950-08-17"},
... )
```

The option applies to requests that contain `year`. A request that uses `date` is left unchanged.

The CDS request for a year still carries the original `month` list. The coordinate ends at the last timestamp that is not after `force_end_date`.

## `time_dims`

The dates have the same name as in the data files: `time` in the GRIB files, `valid_time` in the NetCDF files of CDS. To have them in `valid_time` with GRIB files too, pass `time_dims`, an option of cfgrib, in `open_dataset_kwargs`:

```python
>>> ds = xr.open_dataset(
...     request,
...     engine="ecmwf",
...     open_dataset_kwargs={"time_dims": ["valid_time"]},
... )  # doctest: +SKIP

```

Don't use it for a forecast, i.e. a request with `step` or `leadtime_hour`, split with `request_chunks`: the dates you ask for are when the forecast starts, so they must stay in `time`.

The GRIB files of ERA5 precipitation have another date in `time`: for 15 January at 00:00 it is 14 January at 18:00, and `step` is 6 hours. xarray-ecmwf gives you the date you asked for: `time` is 15 January at 00:00, and there is no `step`. It does so only for `reanalysis-era5-single-levels` and `reanalysis-era5-land`. To have `time` and `step` as in the file, pass `"time_dims": ["time", "step"]` or an `open_dataset` function of your own, and don't use `request_chunks`: a split request always has the dates you asked for.

## License

```
Copyright 2022, B-Open Solutions srl.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
