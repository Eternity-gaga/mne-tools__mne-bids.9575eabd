r"""Write Elekta/Neuromag/MEGIN fine-calibration data to BIDS.

example usage:
$ mne_bids calibration_to_bids --subject_id=01 --session=test
--bids_root=bids_root --file=sss_cal.dat

"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from mne.utils import logger

import mne_bids
from mne_bids import BIDSPath, write_meg_calibration


def run():
    """Run the calibration_to_bids command."""
    from mne.commands.utils import get_optparser

    parser = get_optparser(__file__)
    parser.add_option('--subject_id', dest='subject_id',
                     help='Subject ID (required)', default=None)
    parser.add_option('--session', dest='session',
                     help='Session name', default=None)
    parser.add_option('--bids_root', dest='bids_root',
                     help='Path to BIDS root (required)', default=None)
    parser.add_option('--file', dest='file',
                     help='Path to the calibration file (required)', default=None)

    opt, args = parser.parse_args()
    if not all([opt.subject_id, opt.bids_root, opt.file]):
        parser.print_help()
        raise RuntimeError('--subject_id, --bids_root, and --file must be specified')

    bids_path = BIDSPath(subject=opt.subject_id, session=opt.session,
                         root=opt.bids_root)
    logger.info(f'Writing fine-calibration file to BIDS: {opt.file}')
    write_meg_calibration(opt.file, bids_path)
    logger.info('Done.')


if __name__ == "__main__":
    run()
