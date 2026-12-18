"""
Aakriti - Safe dataset ingestion utilities.

Provides SHA-256 hashing and verified file copying.
Original photographs are never modified.
"""

import hashlib
import os
import shutil
import tempfile

from pathlib import Path


# Read files in blocks of one MiB.
CHUNK_SIZE = 1024 * 1024


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 digest of a file."""

    file_path = Path(file_path)

    hasher = hashlib.sha256()

    with file_path.open("rb") as file:

        for block in iter(
            lambda: file.read(CHUNK_SIZE),
            b"",
        ):
            hasher.update(block)

    return hasher.hexdigest()


def copy_and_verify(
    source: Path,
    destination: Path,
) -> dict:
    """
    Copy one photograph without overwriting existing files.

    Existing identical files are verified and skipped.
    Existing different files are treated as conflicts.
    """

    source = Path(source)
    destination = Path(destination)

    if source.is_symlink():
        raise ValueError(
            f"Source symbolic link is not supported: {source}"
        )

    if not source.is_file():
        raise FileNotFoundError(
            f"Source file missing: {source}"
        )

    if source.resolve() == destination.resolve():
        raise ValueError(
            "Source and destination cannot be the same file."
        )

    source_size = source.stat().st_size

    if source_size == 0:
        raise ValueError(
            f"Empty source file: {source}"
        )

    source_hash = calculate_sha256(source)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.is_symlink():
        raise ValueError(
            f"Destination symbolic link detected: {destination}"
        )

    if destination.exists():

        if not destination.is_file():
            raise FileExistsError(
                f"Destination is not a regular file: {destination}"
            )

        destination_size = destination.stat().st_size

        destination_hash = calculate_sha256(destination)

        if (
            source_hash != destination_hash
            or source_size != destination_size
        ):
            raise FileExistsError(
                f"Different file already exists: {destination}"
            )

        action = "already_verified"

    else:

        temporary_path = None

        try:

            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=".aakriti-",
                suffix=".partial",
                delete=False,
            ) as temporary_file:

                temporary_path = Path(
                    temporary_file.name
                )

                with source.open("rb") as source_file:

                    shutil.copyfileobj(
                        source_file,
                        temporary_file,
                        length=CHUNK_SIZE,
                    )

                temporary_file.flush()

                os.fsync(temporary_file.fileno())

            temporary_hash = calculate_sha256(
                temporary_path
            )

            temporary_size = temporary_path.stat().st_size

            if (
                temporary_hash != source_hash
                or temporary_size != source_size
            ):
                raise IOError(
                    f"Temporary copy verification failed: {source}"
                )

            # Windows os.rename refuses to replace an
            # existing destination file.
            if os.name == "nt":

                os.rename(
                    temporary_path,
                    destination,
                )

            else:

                os.link(
                    temporary_path,
                    destination,
                )

            destination_hash = calculate_sha256(
                destination
            )

            destination_size = destination.stat().st_size

            if (
                source_hash != destination_hash
                or source_size != destination_size
            ):
                raise IOError(
                    f"Final verification failed: {destination}"
                )

            action = "copied_verified"

        finally:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )

    return {
        "source_bytes": source_size,
        "destination_bytes": destination_size,
        "source_sha256": source_hash,
        "destination_sha256": destination_hash,
        "verified": True,
        "action": action,
    }