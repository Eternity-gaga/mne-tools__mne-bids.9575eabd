"""Mark channels in an existing BIDS dataset as "bad".

example usage:
$ mne_bids mark_channels --ch_name="MEG 0112" --description="noisy" \
                         --ch_name="MEG 0131" --description="flat" \
                         --subject_id=01 --task=experiment --session=test \
                         --bids_root=bids_root

"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from mne.utils import logger

import mne_bids
from mne_bids import BIDSPath, mark_channels
from mne_bids.config import reader


def run():
    """Run the mark_channels command."""
    import argparse
    from mne.utils import logger

    parser = argparse.ArgumentParser(description='Mark channels as bad in BIDS dataset')
    parser.add_argument('--ch_name', action='append', required=True,
                       help='Name of the channel to mark as bad')
    parser.add_argument('--description', action='append', required=True,
                       help='Reason for marking the channel as bad')
    parser.add_argument('--subject_id', required=True,
                       help='Subject ID (e.g., "01")')
    parser.add_argument('--task', required=True,
                       help='Task name (e.g., "experiment")')
    parser.add_argument('--session', required=True,
                       help='Session name (e.g., "test")')
    parser.add_argument('--bids_root', required=True,
                       help='Path to BIDS root directory')
    parser.add_argument('--datatype', default='meg',
                       help='Data type (e.g., "meg", "eeg")')
    
    args = parser.parse_args()

    if len(args.ch_name) != len(args.description):
        raise ValueError('Number of channel names and descriptions must match')

    bids_path = BIDSPath(subject=args.subject_id,
                         task=args.task,
                         session=args.session,
                         datatype=args.datatype,
                         root=args.bids_root)
    
    for ch_name, description in zip(args.ch_name, args.description):
        logger.info(f'Marking channel {ch_name} as bad: {description}')
        mark_channels(bids_path=bids_path, ch_names=[ch_name], descriptions=[description])


if __name__ == "__main__":
    run()
