import os
from pathlib import Path
import stat


def supports_directory_descriptors() -> bool:
    return (
        os.name == "posix"
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
        and os.mkdir in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.stat in os.supports_follow_symlinks
        and os.rename in os.supports_dir_fd
    )


def open_directory(path: Path, *, create: bool = False) -> int:
    absolute = Path(os.path.abspath(path))
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(absolute.anchor, os.O_RDONLY | os.O_DIRECTORY)

    try:
        for part in absolute.parts[1:]:
            if create:
                try:
                    os.mkdir(part, dir_fd=descriptor)
                except FileExistsError:
                    pass
            next_descriptor = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def read_file_beneath(base_dir: Path, path: Path) -> bytes:
    base = Path(os.path.abspath(base_dir))
    target = Path(os.path.abspath(path))
    relative = target.relative_to(base)
    if not relative.parts:
        raise OSError(f"Expected a file below '{base}'")

    directory_fd = open_directory(base)
    try:
        for part in relative.parts[:-1]:
            next_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            os.close(directory_fd)
            directory_fd = next_fd

        file_fd = os.open(
            relative.name,
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
        try:
            if not stat.S_ISREG(os.fstat(file_fd).st_mode):
                raise OSError(f"Not a regular file: {target}")
            with os.fdopen(file_fd, "rb") as handle:
                file_fd = -1
                return handle.read()
        finally:
            if file_fd >= 0:
                os.close(file_fd)
    finally:
        os.close(directory_fd)


def write_file_at(directory_fd: int, name: str, content: str) -> None:
    file_fd = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory_fd,
    )
    with os.fdopen(file_fd, "w", encoding="utf-8") as handle:
        handle.write(content)


def descriptor_path(descriptor: int) -> Path | None:
    for proc_root in (Path("/proc/self/fd"), Path("/dev/fd")):
        if proc_root.is_dir():
            return proc_root / str(descriptor)
    return None
