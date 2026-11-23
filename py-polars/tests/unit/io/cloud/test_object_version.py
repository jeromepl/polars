"""Tests for reading a specific version of a cloud object."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.unit.io.cloud.conftest import CountingS3

pytestmark = pytest.mark.slow()


def put_versions(
    s3: CountingS3,
    key: str,
    dfs: list[pl.DataFrame],
    write: Callable[[pl.DataFrame, io.BytesIO], Any],
) -> list[str]:
    """Upload each frame to the same key, returning the version IDs."""
    s3.client.put_bucket_versioning(
        Bucket="bucket", VersioningConfiguration={"Status": "Enabled"}
    )

    version_ids = []
    for df in dfs:
        f = io.BytesIO()
        write(df, f)
        response = s3.client.put_object(Bucket="bucket", Key=key, Body=f.getvalue())
        version_ids.append(response["VersionId"])

    return version_ids


@pytest.mark.parametrize(
    ("scan", "write", "kwargs"),
    [
        (pl.scan_parquet, pl.DataFrame.write_parquet, {}),
        (pl.scan_parquet, pl.DataFrame.write_parquet, {"glob": False}),
        (pl.scan_ipc, pl.DataFrame.write_ipc, {}),
        (pl.scan_ipc, pl.DataFrame.write_ipc, {"glob": False}),
        (pl.scan_csv, pl.DataFrame.write_csv, {}),
        (pl.scan_csv, pl.DataFrame.write_csv, {"glob": False}),
        (pl.scan_ndjson, pl.DataFrame.write_ndjson, {}),
    ],
)
def test_scan_s3_object_version(
    s3: CountingS3,
    scan: Callable[..., pl.LazyFrame],
    write: Callable[[pl.DataFrame, io.BytesIO], Any],
    kwargs: dict[str, Any],
) -> None:
    dfs = [pl.DataFrame({"a": [1, 2, 3]}), pl.DataFrame({"a": [4, 5]})]
    version_ids = put_versions(s3, "data", dfs, write)

    for df, version_id in zip(dfs, version_ids, strict=True):
        out = scan(
            f"s3://bucket/data?versionId={version_id}",
            storage_options=s3.storage_options,
            **kwargs,
        ).collect()
        assert_frame_equal(out, df)

    # No version reads the latest version.
    out = scan("s3://bucket/data", storage_options=s3.storage_options).collect()
    assert_frame_equal(out, dfs[-1])


@pytest.mark.parametrize(
    ("read", "write"),
    [
        (pl.read_parquet, pl.DataFrame.write_parquet),
        (pl.read_ipc, pl.DataFrame.write_ipc),
        (pl.read_csv, pl.DataFrame.write_csv),
        (pl.read_ndjson, pl.DataFrame.write_ndjson),
    ],
)
def test_read_s3_object_version(
    s3: CountingS3,
    read: Callable[..., pl.DataFrame],
    write: Callable[[pl.DataFrame, io.BytesIO], Any],
) -> None:
    dfs = [pl.DataFrame({"a": [1, 2, 3]}), pl.DataFrame({"a": [4, 5]})]
    version_ids = put_versions(s3, "data", dfs, write)

    for df, version_id in zip(dfs, version_ids, strict=True):
        out = read(
            f"s3://bucket/data?versionId={version_id}",
            storage_options=s3.storage_options,
        )
        assert_frame_equal(out, df)


def test_read_parquet_metadata_s3_object_version(s3: CountingS3) -> None:
    def write(df: pl.DataFrame, f: io.BytesIO) -> None:
        df.write_parquet(f, metadata={"version": str(df.height)})

    dfs = [pl.DataFrame({"a": [1, 2, 3]}), pl.DataFrame({"a": [4, 5]})]
    version_ids = put_versions(s3, "data.parquet", dfs, write)

    for df, version_id in zip(dfs, version_ids, strict=True):
        metadata = pl.read_parquet_metadata(
            f"s3://bucket/data.parquet?versionId={version_id}",
            storage_options=s3.storage_options,
        )
        assert metadata["version"] == str(df.height)


def test_scan_s3_object_version_include_file_paths(s3: CountingS3) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    (version_id,) = put_versions(s3, "data.parquet", [df], pl.DataFrame.write_parquet)

    path = f"s3://bucket/data.parquet?versionId={version_id}"
    out = pl.scan_parquet(
        path, storage_options=s3.storage_options, include_file_paths="path"
    ).collect()

    assert out["path"].to_list() == [path] * 3


def test_scan_s3_object_version_not_found(s3: CountingS3) -> None:
    put_versions(
        s3, "data.parquet", [pl.DataFrame({"a": [1]})], pl.DataFrame.write_parquet
    )

    with pytest.raises(OSError):
        pl.scan_parquet(
            "s3://bucket/data.parquet?versionId=nonexistent",
            storage_options=s3.storage_options,
        ).collect()


@pytest.mark.parametrize(
    "path",
    [
        "s3://bucket/*.parquet?versionId=v1",
        "s3://bucket/dir/?versionId=v1",
    ],
)
def test_scan_s3_object_version_not_single_object(s3: CountingS3, path: str) -> None:
    with pytest.raises(
        pl.exceptions.ComputeError, match="object version can only be given"
    ):
        pl.scan_parquet(path, storage_options=s3.storage_options).collect()


def test_sink_s3_object_version_raises(s3: CountingS3) -> None:
    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match="cannot write to a specific object version",
    ):
        pl.LazyFrame({"a": [1]}).sink_parquet(
            "s3://bucket/data.parquet?versionId=v1",
            storage_options=s3.storage_options,
        )
