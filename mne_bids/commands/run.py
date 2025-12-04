"""Command Line Interface for MNE-BIDS."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import glob
import os.path as op
import subprocess
import sys

import mne_bids

mne_bin_dir = op.abspath(op.dirname(mne_bids.__file__))
valid_commands = sorted(glob.glob(op.join(mne_bin_dir, "commands", "mne_bids_*.py")))
valid_commands = [c.split(op.sep)[-1][9:-3] for c in valid_commands]


def print_help():
    """Print the help."""
    print("Usage : mne_bids command options\n")
    print("Accepted commands :\n")
    for c in valid_commands:
        print(f"\t- {c}")
    print(
        "\nExample : mne_bids raw_to_bids --subject_id sub01 --task rest",
        "--raw_file data.edf --bids_root new_path",
    )
    sys.exit(0)


def main():
    """Run main command."""
    if len(sys.argv) < 2 or sys.argv[1] in ('--help', '-h'):
        print_help()
    
    command = sys.argv[1]
    if command not in valid_commands:
        print(f"Unknown command: {command}\n", file=sys.stderr)
        print_help()
        sys.exit(1)
    
    cmd_path = op.join(mne_bin_dir, "commands", f"mne_bids_{command}.py")
    cmd_args = [sys.executable, cmd_path] + sys.argv[2:]
    subprocess.run(cmd_args, check=True)
