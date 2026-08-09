"""

"""

# Each entry is (display name, field_encoded id used by the model, field median h-index)
FIELDS = [
    ("Clinical Medicine",                  2,  46),
    ("Biomedical Research",                0,  48),
    ("Chemistry",                          5,  40),
    ("Earth & Environmental Sciences",     4,  42),
    ("Enabling & Strategic Technologies",  6,  34),
    ("Engineering",                        7,  29),
    ("ICT / Computer Science",             8,  28),
    ("Mathematics & Statistics",           9,  27),
    ("Biology",                            1,  39),
    ("Physics & Astronomy",               10,  39),
    ("Psychology & Cognitive Sciences",   11,  39),
    ("Public Health & Health Services",   12,  34),
    ("Economics & Business",               3,  30),
    ("Agriculture, Fisheries & Forestry", 13,  33),
    ("Social Sciences",                   14,  23),
    ("Built Environment & Design",        15,  28),
    ("Communication & Textual Studies",   16,  19),
    ("Historical Studies",                17,  17),
    ("Philosophy & Theology",             18,  16),
    ("Visual & Performing Arts",          19,  10),
]

COUNTRIES = [
    "United States (USA)", "United Kingdom (GBR)", "Germany (DEU)", "Canada (CAN)",
    "China (CHN)", "Australia (AUS)", "France (FRA)", "Japan (JPN)", "Italy (ITA)",
    "Netherlands (NLD)", "Spain (ESP)", "Switzerland (CHE)", "Sweden (SWE)",
    "South Korea (KOR)", "India (IND)", "Brazil (BRA)", "Israel (ISR)",
    "Denmark (DNK)", "Belgium (BEL)", "Hong Kong (HKG)", "Singapore (SGP)", "Other",
]

# The capstone's offline XGBoost feature importances — shown in the results
# panel as "the model's global view" alongside the per-person tornado chart.
IMPORTANCES = [
    ("Total Citations", 63.6), ("N Citing Papers", 19.9), ("hm-index", 6.5),
    ("Num Publications", 3.0), ("Citations per Paper", 1.7),
    ("Citation Ratio", 1.6), ("Collab Intensity", 1.5),
]

# (model name, test R-squared, is this the best one)
MODELS = [
    ("Linear Regression", 0.8947, False), ("Ridge Regression", 0.8947, False),
    ("Random Forest", 0.9623, False), ("XGBoost", 0.9690, True),
]
