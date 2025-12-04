"""Write raw files to BIDS format.

example usage:  $ mne_bids raw_to_bids --subject_id sub01 --task rest
--raw data.edf --bids_root new_path

"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from itertools import chain, repeat

import mne_bids
from mne_bids import BIDSPath, write_raw_bids
from mne_bids.read import _read_raw


def run():
    """Run the raw_to_bids command."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert raw data to BIDS format')
    parser.add_argument('--subject_id', required=True, help='Subject identifier')
    parser.add_argument('--task', required=True, help='Task name')
    parser.add_argument('--raw', required=True, help='Path to raw data file')
    parser.add_argument('--bids_root', required=True, help='Path to BIDS root directory')
    
    args = parser.parse_args()
    
    raw = _read_raw(args.raw)
    bids_path = BIDSPath(subject=args.subject_id, task=args.task, root=args.bids_root)
    write_raw_bids(raw, bids_path)


if __name__ == "__main__":
    run()
