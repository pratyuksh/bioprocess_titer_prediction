from enum import Enum


class ExpFeaturesEnum(Enum):
    EXP_DURATION = 0
    IVCD = 1
    VCD_MAX = 2
    VCD_MAX_INDEX = 3
    LYSED_END = 4
    TOTAL_FEED_GLC = 5
    TOTAL_FEED_GLN = 6
    GLC_MIN = 7
    GLC_MAX = 8
    GLC_END = 9
    GLN_MIN = 10
    GLN_MAX = 11
    GLN_END = 12
    AMM_MAX = 13
    AMM_MAX_INDEX = 14
    LAC_END = 15
    TEMP_START = 16
    TEMP_END = 17
    TEMP_SHIFT = 18
    PH_START = 19
    PH_END = 20
    PH_SHIFT = 21
    STIR = 22
    DO = 23
