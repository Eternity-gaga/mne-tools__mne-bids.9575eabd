"""Define coil types for MEG."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

from mne.io.constants import FIFF


def get_coil_types():
    """Return all known coil types.

    Returns
    -------
    coil_types : dict
        The keys contain the channel types, and the values contain the
        corresponding values in the info['chs'][idx]['kind']

    """
    coil_types = {
        'megmag': [FIFF.FIFFV_COIL_VV_MAG_T1,
                   FIFF.FIFFV_COIL_VV_MAG_T2,
                   FIFF.FIFFV_COIL_VV_MAG_T3,
                   FIFF.FIFFV_COIL_VV_MAG_W,
                   FIFF.FIFFV_COIL_MAGNES_MAG,
                   FIFF.FIFFV_COIL_CTF_GRAD,
                   FIFF.FIFFV_COIL_KIT_GRAD,
                   FIFF.FIFFV_COIL_BABY_MAG],
        'megrefmag': [FIFF.FIFFV_COIL_VV_MAG_R,
                      FIFF.FIFFV_COIL_MAGNES_REF_MAG,
                      FIFF.FIFFV_COIL_MAGNES_OFFDIAG_REF_GRAD,
                      FIFF.FIFFV_COIL_BABY_REF_MAG],
        'meggradaxial': [FIFF.FIFFV_COIL_VV_PLANAR_T1,
                         FIFF.FIFFV_COIL_VV_PLANAR_T2,
                         FIFF.FIFFV_COIL_VV_PLANAR_T3,
                         FIFF.FIFFV_COIL_VV_PLANAR_W,
                         FIFF.FIFFV_COIL_MAGNES_GRAD],
        'megrefgradaxial': [FIFF.FIFFV_COIL_VV_PLANAR_R,
                            FIFF.FIFFV_COIL_MAGNES_REF_GRAD,
                            FIFF.FIFFV_COIL_MAGNES_OFFDIAG_REF_GRAD],
        'meggradplanar': [FIFF.FIFFV_COIL_NM_122,
                          FIFF.FIFFV_COIL_NM_123,
                          FIFF.FIFFV_COIL_NM_124,
                          FIFF.FIFFV_COIL_NM_125,
                          FIFF.FIFFV_COIL_NM_126,
                          FIFF.FIFFV_COIL_NM_127,
                          FIFF.FIFFV_COIL_NM_128,
                          FIFF.FIFFV_COIL_NM_204,
                          FIFF.FIFFV_COIL_NM_205,
                          FIFF.FIFFV_COIL_NM_206,
                          FIFF.FIFFV_COIL_NM_207,
                          FIFF.FIFFV_COIL_NM_208,
                          FIFF.FIFFV_COIL_NM_209,
                          FIFF.FIFFV_COIL_NM_210,
                          FIFF.FIFFV_COIL_NM_211,
                          FIFF.FIFFV_COIL_NM_212,
                          FIFF.FIFFV_COIL_NM_213,
                          FIFF.FIFFV_COIL_NM_214,
                          FIFF.FIFFV_COIL_NM_215,
                          FIFF.FIFFV_COIL_NM_216,
                          FIFF.FIFFV_COIL_NM_217,
                          FIFF.FIFFV_COIL_NM_218,
                          FIFF.FIFFV_COIL_NM_219,
                          FIFF.FIFFV_COIL_NM_220,
                          FIFF.FIFFV_COIL_NM_221,
                          FIFF.FIFFV_COIL_NM_222,
                          FIFF.FIFFV_COIL_NM_223,
                          FIFF.FIFFV_COIL_NM_224,
                          FIFF.FIFFV_COIL_NM_225,
                          FIFF.FIFFV_COIL_NM_226,
                          FIFF.FIFFV_COIL_NM_227,
                          FIFF.FIFFV_COIL_NM_228,
                          FIFF.FIFFV_COIL_NM_229,
                          FIFF.FIFFV_COIL_NM_230,
                          FIFF.FIFFV_COIL_NM_231,
                          FIFF.FIFFV_COIL_NM_232,
                          FIFF.FIFFV_COIL_NM_233,
                          FIFF.FIFFV_COIL_NM_234,
                          FIFF.FIFFV_COIL_NM_235,
                          FIFF.FIFFV_COIL_NM_236,
                          FIFF.FIFFV_COIL_NM_237,
                          FIFF.FIFFV_COIL_NM_238,
                          FIFF.FIFFV_COIL_NM_239,
                          FIFF.FIFFV_COIL_NM_240,
                          FIFF.FIFFV_COIL_NM_241,
                          FIFF.FIFFV_COIL_NM_242,
                          FIFF.FIFFV_COIL_NM_243,
                          FIFF.FIFFV_COIL_NM_244,
                          FIFF.FIFFV_COIL_NM_245,
                          FIFF.FIFFV_COIL_NM_246,
                          FIFF.FIFFV_COIL_NM_247,
                          FIFF.FIFFV_COIL_NM_248,
                          FIFF.FIFFV_COIL_NM_249,
                          FIFF.FIFFV_COIL_NM_250,
                          FIFF.FIFFV_COIL_NM_251,
                          FIFF.FIFFV_COIL_NM_252,
                          FIFF.FIFFV_COIL_NM_253,
                          FIFF.FIFFV_COIL_NM_254,
                          FIFF.FIFFV_COIL_NM_255]
    }
    return coil_types


def coil_type(info, idx, ch_type="n/a"):
    """Get coil type.

    Parameters
    ----------
    info : dict
        Measurement info
    idx : int
        Index of channel
    ch_type : str
        Channel type to fall back upon if a more specific
        type is not found

    Returns
    -------
    type : 'meggradaxial' | 'megrefgradaxial' | 'meggradplanar'
           'megmag' | 'megrefmag' | 'eeg' | 'misc'
        Type of coil

    """
    ch = info["chs"][idx]
    for key, values in get_coil_types().items():
        if ch["coil_type"] in values:
            return key
    return ch_type
