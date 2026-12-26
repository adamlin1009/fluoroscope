"""Study parameters fixed in source for the train rehearsal and external evaluation."""

PRIMARY = 100
MARGIN = 0.01
ALPHA = 0.025
PREFIX_SEED = 610217  # paired cluster resampling with fixed prefixes
REFIT_SEED = 610218  # joint cluster resampling with new 100-label audits
OPTIMISM_SEED = 610219
DRAWS = {"train": 500, "test": 5000}
REFITS = {"train": 120, "test": 2000}
OPTIMISM_DRAWS = 1000
MAX_ATTEMPTS = 100
WORKERS = 4
