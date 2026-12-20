"""PyInstaller entry script of the desktop app: starts ``clause_xray.desktop.main``.

A separate file instead of pointing PyInstaller at desktop.py: the package is then imported
as a package (``clause_xray.desktop``), exactly as when it runs from source, and relative
imports and ``__name__`` checks behave the same in both.
"""

import sys

from clause_xray.desktop import main

if __name__ == "__main__":
    sys.exit(main())
