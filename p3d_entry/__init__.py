"""Self-contained 3D ink prediction entry (page-finder + surfaces + reader)."""
import getpass
import os

# PyTorch asks for the login name while it is loaded and stops with "getpwuid(): uid not found" if the user id has none, as in a
# container started with `docker run --user 1234`. Any name will do.
try:
    getpass.getuser()
except (KeyError, OSError, ImportError):
    os.environ["LOGNAME"] = f"uid{os.getuid()}" if hasattr(os, "getuid") else "user"
