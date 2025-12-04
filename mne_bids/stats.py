"""Some functions to extract stats from a BIDS dataset."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from mne_bids import BIDSPath, get_datatypes
from mne_bids.config import EPHY_ALLOWED_DATATYPES


def count_events(root_or_path, datatype='auto'):
    """Count events present in dataset.

    Parameters
    ----------
    root_or_path : path-like | mne_bids.BIDSPath
        If str or Path it is the root folder of the BIDS dataset.
        If a BIDSPath is passed it allows to limit the count
        to a subject, a session or a run by only considering
        the event files that match this BIDSPath.
    datatype : str
        Type of the data recording. Can be ``meg``, ``eeg``,
        ``ieeg`` or ``auto``. If ``auto`` and a :class:`mne_bids.BIDSPath`
        isinstance is passed as ``root_or_path`` which has a ``datatype``
        attribute set, then this data type will be used. Otherwise, only
        one data type should be present in the dataset to avoid any
        ambiguity.

    Returns
    -------
    counts : pandas.DataFrame
        The pandas dataframe containing all the counts of trial_type
        in all matching events.tsv files.

    Notes
    -----
    .. versionchanged:: 0.15
       Table values were changed from floats (with NaN for missing values)
       to Pandas nullable integer arrays.
    """
    import pandas as pd
    from pathlib import Path
    from mne_bids import BIDSPath, get_entities_from_fname
    
    # Handle input arguments
    if isinstance(root_or_path, BIDSPath):
        bids_path = root_or_path.copy()
        if datatype == 'auto' and bids_path.datatype is not None:
            datatype = bids_path.datatype
    else:
        bids_path = BIDSPath(root=root_or_path)
    
    # Determine datatype if auto
    if datatype == 'auto':
        datatypes = get_datatypes(bids_path.root)
        if len(datatypes) != 1:
            raise ValueError('Multiple datatypes found in dataset. Please specify '
                           'which datatype to use.')
        datatype = datatypes[0]
    
    if datatype not in EPHY_ALLOWED_DATATYPES:
        raise ValueError(f'datatype must be one of {EPHY_ALLOWED_DATATYPES}, '
                       f'got {datatype}')
    
    # Find all matching event files
    bids_path.datatype = datatype
    bids_path.suffix = 'events'
    bids_path.extension = '.tsv'
    event_files = bids_path.match()
    
    if not event_files:
        return pd.DataFrame()
    
    # Collect all event counts
    all_counts = []
    for event_file in event_files:
        # Read events file
        events = pd.read_csv(event_file.fpath, sep='\t')
        
        # Get entities from filename
        entities = get_entities_from_fname(event_file.fpath.name)
        
        # Count events by trial_type
        counts = events['trial_type'].value_counts().to_frame(name='count')
        counts.index.name = 'trial_type'
        counts = counts.reset_index()
        
        # Add file metadata
        for key, value in entities.items():
            counts[key] = value
        
        all_counts.append(counts)
    
    # Combine all counts into single DataFrame
    if not all_counts:
        return pd.DataFrame()
    
    combined = pd.concat(all_counts, ignore_index=True)
    
    # Pivot to get counts by trial_type across files
    index_cols = ['subject', 'session', 'task', 'run', 'acquisition', 'processing']
    index_cols = [col for col in index_cols if col in combined.columns]
    
    if index_cols:
        counts_df = combined.pivot_table(
            index=index_cols,
            columns='trial_type',
            values='count',
            aggfunc='sum'
        )
    else:
        counts_df = combined.pivot_table(
            columns='trial_type',
            values='count',
            aggfunc='sum'
        )
    
    # Convert to nullable integer type
    counts_df = counts_df.astype('Int64')
    
    return counts_df
