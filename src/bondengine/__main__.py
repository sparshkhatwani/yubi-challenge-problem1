"""Entry point: `python -m bondengine`."""

import platform

from bondengine import __version__


def main() -> None:
    print(f"bondengine {__version__} on Python {platform.python_version()}")


if __name__ == "__main__":
    main()
