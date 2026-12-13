"""Record every file a SpireShift Python process opens (packing list for a cloud machine).

Active only when SPIRESHIFT_TRACE_OPENS names a folder: each process (trainer and every
game worker, which inherit the setting) appends the paths it opens to <folder>/<pid>.txt.
Nothing else changes. See docs/linux-cloud-v1.md ("What to upload").
"""

import os
import sys

_folder = os.environ.get("SPIRESHIFT_TRACE_OPENS")
if _folder:
    _seen = set()
    _out = open(os.path.join(_folder, f"{os.getpid()}.txt"), "a", buffering=1)  # noqa: SIM115

    def _hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(args[0]))
            if path not in _seen:
                _seen.add(path)
                _out.write(path + "\n")

    sys.addaudithook(_hook)
