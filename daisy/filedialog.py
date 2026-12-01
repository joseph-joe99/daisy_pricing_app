"""Native "open file" dialog for the path boxes in the app.

The dialog opens on the computer that runs Daisy (the server), not in the browser, so it is only useful when the app
runs on the machine whose files you want to pick. It blocks until the user chooses or cancels, so call it from a
worker thread, not from the event loop.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys

# File types offered by default: CSV files, for the data boxes.
CSV_FILETYPES = [("CSV files", ["*.csv"])]

# Tk fallback for Linux and any other platform: prints the chosen path, or nothing if the dialog was cancelled.
# argv: title, then the file types as JSON [[description, [patterns]], ...].
_TK_SCRIPT = """
import json
import sys
import tkinter as tk
from tkinter import filedialog
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
types = [(name, " ".join(patterns)) for name, patterns in json.loads(sys.argv[2])] + [("All files", "*.*")]
path = filedialog.askopenfilename(title=sys.argv[1], filetypes=types)
root.destroy()
if path:
    print(path)
"""

# Windows: the standard Open dialog through PowerShell (no extra packages needed).
_POWERSHELL_SCRIPT = """
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = '{title}'
$dialog.Filter = '{filter}'
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $dialog.FileName }}
"""


def _quote_applescript(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def pick_file(title: str = "Choose a file", filetypes: list | None = None) -> str | None:
    """Show a native open-file dialog and return the chosen path, or None if the user cancelled or no dialog could open.

    ``filetypes`` is a list of (description, [patterns]) pairs, e.g. [("Tuning results", ["*.json", "*.zip"])]; the
    dialog also offers all files. Defaults to CSV files.
    """
    filetypes = filetypes or CSV_FILETYPES
    filter_text = "|".join(
        f"{name} ({';'.join(patterns)})|{';'.join(patterns)}" for name, patterns in filetypes
    ) + "|All files (*.*)|*.*"
    try:
        if sys.platform == "darwin":
            prompt = _quote_applescript(title)
            script = f'POSIX path of (choose file with prompt "{prompt}")'
            command = ["osascript", "-e", script]
        elif sys.platform.startswith("win"):
            # the script goes in as base64 so quotes and line breaks in it cannot be mangled on the command line
            script = _POWERSHELL_SCRIPT.format(
                title=title.replace("'", "''"), filter=filter_text.replace("'", "''")
            )
            encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
            command = ["powershell", "-NoProfile", "-STA", "-EncodedCommand", encoded]
        else:
            command = [sys.executable, "-c", _TK_SCRIPT, title, json.dumps([[n, p] for n, p in filetypes])]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # no console window flashes on Windows
        )
    except OSError:
        return None
    # osascript exits non-zero when the user cancels; the other dialogs print nothing when cancelled
    path = result.stdout.strip()
    return path or None
