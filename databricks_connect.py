"""List the contents of a Databricks Unity Catalog volume (Volve data).

UI link:
  https://dbc-a2f41c1c-aee2.cloud.databricks.com/explore/data/volumes/equinor_asa_volve_data_village/public/volve
maps to the volume path:
  /Volumes/equinor_asa_volve_data_village/public/volve

Authentication (pick one):
  1. Environment variables:
       export DATABRICKS_HOST=https://dbc-a2f41c1c-aee2.cloud.databricks.com
       export DATABRICKS_TOKEN=dapi...            # personal access token
  2. A profile in ~/.databrickscfg (e.g. created by `databricks auth login`),
     selected with --profile NAME.

Usage:
  uv run databricks_connect.py                       # top level of the volume
  uv run databricks_connect.py Well_logs             # a subfolder
  uv run databricks_connect.py -r --max-depth 2      # recurse
"""

import argparse
import os
import sys

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError
from dotenv import load_dotenv

# Load DATABRICKS_TOKEN (and optionally DATABRICKS_HOST) from .env next to this script.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

DEFAULT_HOST = "https://dbc-a2f41c1c-aee2.cloud.databricks.com"
VOLUME_ROOT = "/Volumes/equinor_asa_volve_data_village/public/volve"


def human_size(n):
    if n is None:
        return ""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def list_dir(w, path, recursive=False, max_depth=1, depth=0):
    """Print the entries under `path`; return (n_dirs, n_files, total_bytes)."""
    n_dirs = n_files = total = 0
    entries = sorted(
        w.files.list_directory_contents(path),
        key=lambda e: (not e.is_directory, e.name.lower()),
    )
    indent = "    " * depth
    for e in entries:
        if e.is_directory:
            n_dirs += 1
            print(f"{indent}[DIR]  {e.name}/")
            if recursive and depth + 1 < max_depth:
                d, f, t = list_dir(w, e.path, recursive, max_depth, depth + 1)
                n_dirs, n_files, total = n_dirs + d, n_files + f, total + t
        else:
            n_files += 1
            total += e.file_size or 0
            print(f"{indent}       {e.name:<50} {human_size(e.file_size):>10}")
    return n_dirs, n_files, total


def main():
    p = argparse.ArgumentParser(description="List a Databricks volume directory.")
    p.add_argument("subpath", nargs="?", default="",
                   help="path relative to the volume root (default: root)")
    p.add_argument("-r", "--recursive", action="store_true", help="recurse into folders")
    p.add_argument("--max-depth", type=int, default=3,
                   help="max depth when recursing (default 3)")
    p.add_argument("--profile", help="profile name in ~/.databrickscfg")
    args = p.parse_args()

    try:
        if args.profile:
            w = WorkspaceClient(profile=args.profile)
        else:
            # Uses DATABRICKS_HOST/DATABRICKS_TOKEN env vars or the DEFAULT profile;
            # the host defaults to the Volve workspace if none is configured.
            w = WorkspaceClient(host=None if os.environ.get("DATABRICKS_HOST") else DEFAULT_HOST)
    except ValueError as exc:  # the SDK raises ValueError when it finds no credentials
        sys.exit(
            "Authentication error: no Databricks credentials found.\n"
            f"  export DATABRICKS_HOST={DEFAULT_HOST}\n"
            "  export DATABRICKS_TOKEN=dapi...   # User Settings > Developer > Access tokens\n"
            f"\n(details: {exc})"
        )

    path = f"{VOLUME_ROOT}/{args.subpath.strip('/')}".rstrip("/")
    print(f"Workspace: {w.config.host}")
    print(f"Listing:   {path}\n")

    try:
        d, f, t = list_dir(w, path, args.recursive, args.max_depth if args.recursive else 1)
    except DatabricksError as exc:
        sys.exit(f"Databricks error: {exc}")

    print(f"\n{d} folder(s), {f} file(s), {human_size(t)} in listed files")


if __name__ == "__main__":
    main()
