
import sqlite3
from pathlib import Path
from contextlib import closing


class DatabaseManager:

    @staticmethod
    def copy_database(
        source_path: str | Path,
        destination_path: str | Path,
    ) -> None:
        source = Path(source_path).expanduser().resolve()
        destination = Path(destination_path).expanduser().resolve()

        if not source.is_file():
            raise FileNotFoundError(
                f"Source database does not exist: {source}"
            )

        if source == destination:
            raise ValueError(
                "Source and destination paths must be different."
            )

        if destination.exists():
            raise FileExistsError(
                f"Destination database already exists: {destination}"
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:
            with closing(sqlite3.connect(source)) as source_connection:
                with closing(sqlite3.connect(destination)) as destination_connection:
                    source_connection.backup(destination_connection)

                    result = destination_connection.execute(
                        "PRAGMA integrity_check"
                    ).fetchone()

                    if result is None or result[0] != "ok":
                        raise sqlite3.DatabaseError(
                            "Destination database integrity check failed."
                        )

                    destination_connection.commit()

        except Exception as original_error:
            try:
                DatabaseManager.cleanup_database_files(destination)

            except OSError as cleanup_error:
                raise RuntimeError(
                    f"Database copy failed: {original_error}\n\n"
                    f"Cleanup also failed: {cleanup_error}"
                ) from original_error

            raise

    @staticmethod
    def move_database(
        source_path: str | Path,
        destination_path: str | Path,
    ) -> None:
        """Prepare a move by copying the database.

        The source remains untouched until settings are saved.
        """
        DatabaseManager.copy_database(
            source_path=source_path,
            destination_path=destination_path,
        )

    @staticmethod
    def delete_database(
        database_path: str | Path,
    ) -> None:
        """Delete a database and its SQLite sidecar files."""
        database = Path(database_path).expanduser().resolve()

        if database.exists():
            database.unlink()

        cleanup_errors = []

        for suffix in ("-wal", "-shm", "-journal"):
            sidecar = Path(f"{database}{suffix}")

            try:
                if sidecar.exists():
                    sidecar.unlink()
            except OSError as exc:
                cleanup_errors.append(
                    f"{sidecar}: {exc}"
                )

        if cleanup_errors:
            raise OSError(
                "Database was deleted, but some sidecar files "
                "could not be removed:\n"
                + "\n".join(cleanup_errors)
            )

    @staticmethod
    def prepare_database(
        source_path: str | Path,
        destination_path: str | Path,
        mode: str,
    ) -> None:
        source = Path(source_path).expanduser().resolve()
        destination = Path(destination_path).expanduser().resolve()

        if mode not in ("create", "copy", "move"):
            raise ValueError(
                "Mode must be 'create', 'copy', or 'move'."
            )

        if source == destination:
            return

        if mode == "create":
            if destination.exists():
                raise FileExistsError(
                    f"Destination database already exists: {destination}"
                )
            return

        if mode == "copy":
            DatabaseManager.copy_database(
                source_path=source,
                destination_path=destination,
            )
            return

        if mode == "move":
            DatabaseManager.move_database(
                source_path=source,
                destination_path=destination,
            )

    @staticmethod
    def cleanup_database_files(
        database_path: str | Path,
    ) -> None:
        """Remove a database and all its SQLite-related files."""
        database = Path(database_path).expanduser().resolve()

        cleanup_errors = []

        for suffix in ("", "-wal", "-shm", "-journal"):
            file_path = Path(f"{database}{suffix}")

            try:
                if file_path.exists():
                    file_path.unlink()
            except OSError as exc:
                cleanup_errors.append(
                    f"{file_path}: {exc}"
                )

        if cleanup_errors:
            raise OSError(
                "Could not clean up database files:\n"
                + "\n".join(cleanup_errors)
            )
