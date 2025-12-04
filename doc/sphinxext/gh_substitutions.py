"""Provide a convenient way to link to GitHub issues and pull requests.

Link to any issue or PR using :gh:`issue-or-pr-number`.

Adapted from:
https://doughellmann.com/blog/2010/05/09/defining-custom-roles-in-sphinx/

"""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from docutils.nodes import reference
from docutils.parsers.rst.roles import set_classes


def gh_role(name, rawtext, text, lineno, inliner, options={}, content=[]):
    """Link to a GitHub issue."""
    base_url = "https://github.com/mne-tools/mne-bids/issues/"
    try:
        issue_num = int(text)
        if issue_num <= 0:
            raise ValueError
    except ValueError:
        msg = inliner.reporter.error(
            f'GitHub issue number must be a positive integer; "{text}" is invalid',
            line=lineno,
        )
        prb = inliner.problematic(rawtext, rawtext, msg)
        return [prb], [msg]
    
    ref = f"{base_url}{issue_num}"
    node = reference(rawtext, f"#{text}", refuri=ref, **options)
    set_classes(options)
    return [node], []


def setup(app):
    """Do setup."""
    app.add_role("gh", gh_role)
    return
