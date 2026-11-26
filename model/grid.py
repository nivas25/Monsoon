"""India grid constants shared by the emulator.

Day-of-year advance uses the 365.25-day year specified for IndiaFiLM-UNet.
The public API still sends doy_sincos of the last input day; this module only
holds the grid.
"""

from __future__ import annotations

import math

N_LAT = 32
N_LON = 36
N_CH = 6
T_IN = 3
YEAR_DAYS = 365.25
DTH = 2.0 * math.pi / YEAR_DAYS

CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")
CH_T2M, CH_TP, CH_U, CH_V, CH_MSL, CH_TCWV = 0, 1, 2, 3, 4, 5
CONTINUOUS = (0, 2, 3, 4, 5)

LAT0 = 6.5
LON0 = 65.5
M_PER_DEG = 111_320.0

T2M_MIN, T2M_MAX = 233.15, 333.15
TP_MIN, TP_MAX = 0.0, 450.0
WIND_MAX = 45.0
MSL_MIN, MSL_MAX = 92000.0, 106000.0
TCWV_MIN, TCWV_MAX = 0.15, 120.0

N_HARM = 6
N_BASIS = 13  # 1 + 2 * 6
LOG_TP_MAX = 5.6
ANOM_CLAMP = 8.0
TP_STD_REF = 7.5533
