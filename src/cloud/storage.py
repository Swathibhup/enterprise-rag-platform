"""Optional S3 archive of original uploads (UPLOADS_BUCKET), so documents can be re-indexed later."""

from __future__ import annotations

import os
from pathlib import Path

from src.utils.helpers import safe_stem


def _bucket() -> str | None:
    return os.getenv("UPLOADS_BUCKET", "").strip() or None


def _key(document: str) -> str:
    return f"uploads/{safe_stem(document)}/{Path(document).name}"


def archive_upload(path: str | Path, document: str, owner: str | None = None) -> str | None:
    bucket = _bucket()
    if not bucket:
        return None
    import boto3

    key = _key(document)
    boto3.client("s3").upload_file(str(path), bucket, key,
                                   ExtraArgs={"ServerSideEncryption": "aws:kms",
                                              "Metadata": {"owner": owner or "", "document": safe_stem(document)}})
    return f"s3://{bucket}/{key}"


def delete_archived(document: str) -> bool:
    bucket = _bucket()
    if not bucket:
        return False
    import boto3

    # The bucket is versioned: remove every version, not just add a delete marker,
    # so "delete document" really removes the original file (finding 6).
    s3, key = boto3.client("s3"), _key(document)
    versions = s3.list_object_versions(Bucket=bucket, Prefix=key)
    targets = [{"Key": v["Key"], "VersionId": v["VersionId"]}
               for v in versions.get("Versions", []) + versions.get("DeleteMarkers", []) if v["Key"] == key]
    if targets:
        s3.delete_objects(Bucket=bucket, Delete={"Objects": targets, "Quiet": True})
    return bool(targets)
