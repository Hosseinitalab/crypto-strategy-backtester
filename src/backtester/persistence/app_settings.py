
import json
from pathlib import Path
import os


class AppSettings:

    def __init__(self, settings_path: str | Path | None = None) -> None:
        self._settings_path = (
            Path(settings_path).expanduser().resolve()
            if settings_path is not None
            else (
                Path.home()
                / ".digital_currency"
                / "settings.json"
            )
        )

        self._settings_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._data = self._load()

    def save(
        self,
        history_database_path: str | Path,
        cache_database_path: str | Path,
    ) -> None:
        history_path = Path(history_database_path).expanduser()
        cache_path = Path(cache_database_path).expanduser()

        if not history_path.name or not cache_path.name:
            raise ValueError("Database paths must include a file name.")

        if history_path.resolve() == cache_path.resolve():
            raise ValueError(
                "History and cache databases must use different paths."
            )

        data = {
            "history_database_path": str(history_path),
            "cache_database_path": str(cache_path),
        }

        self._settings_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = self._settings_path.with_suffix(
            self._settings_path.suffix + ".tmp"
        )

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=4)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, self._settings_path)

        except Exception:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

            raise

        self._data = data

    def reset_to_default(self) -> None:
        default_history_path = (
            Path.home()
            / ".digital_currency"
            / "history"
            / "backtest_history.sqlite3"
        )

        default_cache_path = (
            Path.home()
            / ".digital_currency"
            / "cache"
            / "market_data.sqlite3"
        )

        self.save(
            history_database_path=default_history_path,
            cache_database_path=default_cache_path,
        )

    def _load(self) -> dict[str, str]:
        if not self._settings_path.exists():
            return {}

        try:
            with self._settings_path.open("r", encoding="utf-8-sig") as file:
                data = json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"Could not load application settings: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError("Settings file must contain a JSON object.")

        for key in (
            "history_database_path",
            "cache_database_path",
        ):
            value = data.get(key)

            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"Invalid setting value for '{key}'. "
                    "Expected a string."
                )

        return data

    @property
    def history_database_path(self) -> Path:
        value = self._data.get("history_database_path")
        if value is None:
            return (
                Path.home()
                / ".digital_currency"
                / "history"
                / "backtest_history.sqlite3"
            )
        return Path(value).expanduser()

    @property
    def cache_database_path(self) -> Path:
        value = self._data.get("cache_database_path")
        if value is None:
            return (
                Path.home()
                / ".digital_currency"
                / "cache"
                / "market_data.sqlite3"
            )
        return Path(value).expanduser()
