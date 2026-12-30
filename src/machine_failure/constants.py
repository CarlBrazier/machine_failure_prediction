"""Project constants."""

feature_columns = [
    "footfall",
    "tempMode",
    "AQ",
    "USS",
    "CS",
    "VOC",
    "RP",
    "IP",
    "Temperature",
]

engineered_columns = [
    "VOC_x_AQ",
    "temp_band",
    "uss_critical",
]