r"""Inspect MEG and EEG raw data, and interactively mark channels as bad.

example usage:
$ mne_bids inspect --subject_id=01 --task=experiment --session=test \
--datatype=meg --suffix=meg --bids_root=bids_root

"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from mne.utils import logger

import mne_bids
from mne_bids import BIDSPath, inspect_dataset


def run():
    """Run the mark_channels command."""
    import argparse
    parser = argparse.ArgumentParser(description='Inspect MEG/EEG data and mark bad channels')
    parser.add_argument('--subject_id', required=True, help='Subject ID')
    parser.add_argument('--task', required=True, help='Task name')
    parser.add_argument('--session', help='Session name')
    parser.add_argument('--datatype', choices=['meg', 'eeg'], help='Data type')
    parser.add_argument('--suffix', help='Filename suffix')
    parser.add_argument('--bids_root', required=True, help='Path to BIDS root directory')
    
    args = parser.parse_args()
    
    bids_path = BIDSPath(subject=args.subject_id,
                        task=args.task,
                        session=args.session,
                        datatype=args.datatype,
                        suffix=args.suffix,
                        root=args.bids_root)
    
    logger.info(f'Inspecting dataset: {bids_path}')
    inspect_dataset(bids_path)


if __name__ == "__main__":
    run()
