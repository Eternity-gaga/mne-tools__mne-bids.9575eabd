"""Rename files (making a copy) and update their internal pointers.

example usage: $ mne_bids cp --input myfile.vhdr --output sub-01_task-test.vhdr
"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import mne_bids
from mne_bids.copyfiles import copyfile_brainvision, copyfile_ctf, copyfile_eeglab


def run():
    """Run the cp command."""
    import argparse
    parser = argparse.ArgumentParser(description='Copy and rename brain data files')
    parser.add_argument('--input', required=True, help='Input file path')
    parser.add_argument('--output', required=True, help='Output file path')
    args = parser.parse_args()

    input_file = args.input
    output_file = args.output

    if input_file.endswith('.vhdr'):
        copyfile_brainvision(input_file, output_file)
    elif input_file.endswith('.set'):
        copyfile_eeglab(input_file, output_file)
    elif input_file.endswith('.ds'):
        copyfile_ctf(input_file, output_file)
    else:
        raise ValueError(f'Unsupported file type: {input_file}')


if __name__ == "__main__":
    run()
