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
Dimensions:     (valid_time: 2, latitude: 721, longitude: 1440)
Coordinates:
    number      int64 ...
  * valid_time  (valid_time) datetime64[ns] 2002-01-15 2002-01-15T12:00:00
    surface     float64 ...
  * latitude    (latitude) float64 90.0 89.75 89.5 89.25 ... -89.5 -89.75 -90.0
  * longitude   (longitude) float64 0.0 0.25 0.5 0.75 ... 359.2 359.5 359.8
Data variables:
    t2m         (valid_time, latitude, longitude) float32 ...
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
| **schema files** | metadata-only `.zarr` files, one per variable and way of opening it (`open_dataset` and `open_dataset_kwargs`), that give the dataset its coordinates, attributes and dtype | always |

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

For a request built from `year`, `month`, `day`, and `time`, the time coordinate is every combination of those lists, in ascending order. Timestamps after `force_end_date` are dropped. A timestamp equal to it stays. The dataset coordinate ends at the last remaining timestamp, also when only one chunk is left. With a monthly series on day `01` and `force_end_date` `1950-08-17`, the last time is `1950-08-01`.

```python
>>> ds = xr.open_dataset(
...     request,
...     engine="ecmwf",
...     request_chunks={"year": 1},
...     request_chunker_kwargs={"force_end_date": "1950-08-17"},
... )
```

The option applies only to these requests, because the combinations of the lists can go past the date you want to stop at. A request that uses `date` is left unchanged: it is an interval, so you can end it where you want.

The CDS request for a year still carries the original `month` list. The coordinate ends at the last timestamp that is not after `force_end_date`.

## Missing dates

CDS can return fewer dates than requested, with no error. When a request is split with `request_chunks`, or is made of `year`, `month`, `day` and `time` lists and has `force_end_date`:

- the dates missing at the start of the first request chunk are NaN, because the dataset starts later;
- reading any other missing date is an error, e.g. a date that is not published yet. To leave it out of the dataset, use `force_end_date`, or end the `date` interval before it.

With dask, select the dates before anything else: otherwise a whole request chunk can be read, with its missing dates too.

## `time_dims`

The dates of the dataset are in `valid_time`: the date each value is for. For the hourly data of ERA5 and ERA5-Land these are the dates you ask for.

The GRIB files also have `time`, when the forecast started, and `step`, how much later the value is. To have these two instead, pass `time_dims`, an option of cfgrib, in `open_dataset_kwargs`:

```python
>>> ds = xr.open_dataset(
...     request,
...     engine="ecmwf",
...     open_dataset_kwargs={"time_dims": ["time", "step"]},
... )  # doctest: +SKIP

```

You need it for:

- forecasts: the one of 1 September and the one of 2 September both have a value for 3 September, and `valid_time` has room for only one of them;
- datasets with the date you ask for in `time`, like the monthly means of ERA5-Land: the temperature of January 1950 has 1 January in `time` and 2 January in `valid_time`.

If you pass your own `open_dataset` function or another `engine`, the dates have the names they get there.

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
