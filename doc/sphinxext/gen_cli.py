"""Custom sphinx extension to generate docs for the command line interface.

Inspired by MNE-Python's `gen_commands.py`
see: github.com/mne-tools/mne-python/blob/main/doc/sphinxext/gen_commands.py
"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import glob
import os
import shutil
import sys
from os import path as op

import sphinx.util
from mne.utils import hashfunc, run_subprocess


def setup(app):
    """Set up the app."""
    app.connect("builder-inited", generate_cli_rst)


# Header markings go:
# 1. =/= : Page title
# 2. =   : Command name
# 3. -/- : Command description
# 4. -   : Command sections (Examples, Notes)

header = """\
:orphan:

.. _python_cli:

=====================================
MNE-BIDS Command Line Interface (CLI)
=====================================

Here we list the MNE-BIDS tools that you can use from the command line.

"""

command_rst = """

.. _gen_{0}:

{1}
{2}

.. rst-class:: callout

{3}

"""


def generate_cli_rst(app=None):
    """Generate the command line interface docs."""
    from mne_bids.commands import __all__ as commands
    from mne_bids.commands import get_parser_dict

    out_dir = op.join(op.dirname(__file__), "..", "generated")
    out_fname = op.join(out_dir, "cli.rst")
    if not op.isdir(out_dir):
        os.makedirs(out_dir)

    # Write header
    with open(out_fname + ".new", "w") as fid:
        fid.write(header)

        # Get all commands and their parsers
        parser_dict = get_parser_dict()

        for command in sorted(commands):
            parser = parser_dict[command]
            # Format command name with underline
            underline = "=" * len(command)
            # Get description from parser
            description = parser.description.replace("\n", " ")
            # Write command documentation
            fid.write(command_rst.format(
                command,
                command,
                underline,
                description
            ))

    _replace_md5(out_fname + ".new")


def _replace_md5(fname):
    """Replace a file based on MD5sum."""
    # adapted from sphinx-gallery
    assert fname.endswith(".new")
    fname_old = fname[:-4]
    if os.path.isfile(fname_old) and hashfunc(fname) == hashfunc(fname_old):
        os.remove(fname)
    else:
        shutil.move(fname, fname_old)


# This is useful for testing/iterating to see what the result looks like
if __name__ == "__main__":
    generate_cli_rst()
