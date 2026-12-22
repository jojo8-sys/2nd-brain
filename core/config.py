"""Where things live on disk, the user's settings, and which folders may be watched."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import BaseModel, ConfigDict

from core import SecondBrainError

APP_NAME = "Second Brain"
DATA_DIR_ENV = "SECOND_BRAIN_DATA_DIR"
MAX_LOG_BYTES = 1_000_000

WorkflowType = Literal["contradiction_audit", "decision_matrix", "active_recall"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
SynthesisModel = Literal["claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6"]

log = logging.getLogger("second_brain")


class Settings(BaseModel):
    """User choices, stored in the database so the app and the MCP server always agree."""

    model_config = ConfigDict(extra="ignore")

    briefs_dir: str | None = None
    synthesis_model: SynthesisModel = "claude-opus-5-6"
    synthesis_effort: Effort = "medium"
    claude_tagging: bool = False
    refusal_fallback: bool = True
    onboarded: bool = False


@dataclass(frozen=True)
class AppPaths:
    data_dir: Path
    default_briefs_dir: Path

    @property
    def database(self) -> Path:
        return self.data_dir / "vault.sqlite3"

    @property
    def index_lock(self) -> Path:
        return self.data_dir / "indexer.lock"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def briefs_dir(self, settings: Settings) -> Path:
        return Path(settings.briefs_dir) if settings.briefs_dir else self.default_briefs_dir


def app_paths() -> AppPaths:
    """Standard per-user locations, or one self-contained folder when SECOND_BRAIN_DATA_DIR is set."""
    override = os.environ.get(DATA_DIR_ENV, "").strip()
    if override:
        data_dir = Path(override).expanduser().resolve()
        return AppPaths(data_dir, data_dir / "Briefs")
    return AppPaths(
        platformdirs.user_data_path(APP_NAME, appauthor=False),
        platformdirs.user_documents_path() / APP_NAME / "Briefs",
    )


def resource_dir() -> Path:
    """Folder holding bundled read-only files such as `ui/`, from source or inside a PyInstaller build."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))


def make_private_dir(path: Path) -> Path:
    """Create a folder only this user can open. Windows profile folders are already private by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(mode=0o700 if os.name == "posix" else 0o777, exist_ok=True)
    return path


def _same_folder(a: Path, b: Path) -> bool:
    """Compare by identity, because macOS and Windows treat `Notes` and `notes` as the same folder."""
    try:
        return a.samefile(b)
    except OSError:
        return a == b


def is_inside(path: Path, folder: Path) -> bool:
    """True if `path` is `folder` or anywhere below it."""
    return any(_same_folder(candidate, folder) for candidate in (path, *path.parents))


def _open_folder(raw: str) -> Path:
    if not raw.strip():
        raise SecondBrainError("Choose a folder first.")
    typed = Path(raw.strip().strip('"')).expanduser()
    if not typed.is_absolute():
        raise SecondBrainError("Enter the folder's full path, starting from the drive or root.")
    try:
        folder = typed.resolve(strict=True)
        with os.scandir(folder):
            pass
    except NotADirectoryError:
        raise SecondBrainError("That is a file. Choose the folder that contains it.") from None
    except PermissionError:
        raise SecondBrainError(
            "Your computer didn't allow access to that folder. Check its permissions, then try again."
        ) from None
    except (OSError, RuntimeError):
        raise SecondBrainError("That folder doesn't exist or can't be opened.") from None
    return folder


def check_watch_folder(raw: str, *, watched: Iterable[Path], paths: AppPaths, briefs_dir: Path) -> Path:
    """Return the resolved folder, or explain why it can't be watched.

    Whole drives and the home folder are refused so nobody indexes everything they own by accident.
    """
    folder = _open_folder(raw)
    if folder.parent == folder or os.path.ismount(folder):
        raise SecondBrainError("That is a whole drive. Choose a folder inside it instead.")
    if is_inside(Path.home(), folder):
        raise SecondBrainError(
            "That would include everything in your user account. Choose a folder inside it, such as Notes."
        )
    if is_inside(folder, paths.data_dir):
        raise SecondBrainError("That folder belongs to this app. Choose one that holds your own files.")
    if is_inside(folder, briefs_dir):
        raise SecondBrainError("Saved briefs go in that folder, and briefs are never used as sources.")
    for other in watched:
        if _same_folder(folder, other):
            raise SecondBrainError("That folder is already being watched.")
        if is_inside(folder, other):
            raise SecondBrainError(f"That folder is already covered by “{other.name}”.")
        if is_inside(other, folder):
            raise SecondBrainError(f"That folder contains “{other.name}”. Remove that one first.")
    return folder


def check_briefs_folder(raw: str, *, watched: Iterable[Path], paths: AppPaths) -> Path:
    """Return the resolved folder for saved briefs, creating it if only the last part is missing."""
    typed = Path(raw.strip().strip('"')).expanduser()
    if typed.is_absolute() and not typed.exists() and typed.parent.is_dir():
        try:
            typed.mkdir()
        except OSError:
            raise SecondBrainError("That folder couldn't be created. Choose another one.") from None
    folder = _open_folder(raw)
    if folder.parent == folder or is_inside(Path.home(), folder):
        raise SecondBrainError("Choose a folder just for briefs, not a whole drive or your home folder.")
    if is_inside(folder, paths.data_dir) and not is_inside(folder, paths.default_briefs_dir):
        raise SecondBrainError("That folder belongs to this app. Choose another one.")
    if any(is_inside(other, folder) for other in watched):
        raise SecondBrainError("That folder holds watched files. Choose a separate folder for briefs.")
    return folder


class PrivateFormatter(logging.Formatter):
    """Logs where an error happened but never its message, which can contain file names or document text."""

    def formatException(self, ei) -> str:
        lines = []
        error = ei[1]
        while error is not None:
            lines.append(type(error).__name__)
            frame = error.__traceback__
            while frame is not None:
                code = frame.tb_frame.f_code
                lines.append(f"  {Path(code.co_filename).name}:{frame.tb_lineno} in {code.co_name}")
                frame = frame.tb_next
            error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
        return "\n".join(lines)


def configure_logging(paths: AppPaths, name: str) -> None:
    """Send this app's own log lines to `logs/<name>.log`. Other libraries' messages are not recorded."""
    make_private_dir(paths.logs_dir)
    target = paths.logs_dir / f"{name}.log"
    try:
        mode = "w" if target.exists() and target.stat().st_size > MAX_LOG_BYTES else "a"
        handler = logging.FileHandler(target, mode=mode, encoding="utf-8")
    except OSError:
        return  # a missing log must never stop the app from starting
    handler.setFormatter(PrivateFormatter("%(asctime)s %(levelname)s %(message)s"))
    for old in log.handlers[:]:
        log.removeHandler(old)
        old.close()
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
