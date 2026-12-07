"""Fixed parameters for the Transformer-PMSP experiment."""

INITIAL_JOBS = 80
JOBS_PER_BATCH = 10
ARRIVAL_TIMES = (20.0, 30.0, 40.0, 50.0, 60.0)
MACHINE_TYPES = (1,) * 6 + (2,) * 6
PROCESSING_BOUNDS = (5.0, 15.0)
PROCESSING_FACTORS = {1: 0.8, 2: 1.0}
DUE_TIGHTNESS = 0.1
DUE_RANGE = 0.5

TRAIN_FAMILIES = 8
MAIN_BETA = 0.5
SLOT_COUNT = 32
IDENTITY_DIM = 16
MEAN_SETUP = 10.0
GROUP_COUNT = 4
GROUP_COST_BASE = 4.0
NOISE_SCALE = 0.15

SETUP_SHAPING = 1
FINAL_BONUS = 100
FINAL_BONUS_THRESHOLD = 0.1

DEV_SEED = 7001
HOLDOUT_SEED = 8001
ANCHOR_SEED = 9001
DEV_COUNT = 50
TEST_COUNT = 30
TEST_FAMILY_COUNTS = (8, 12, 16, 32)


MODEL_CONFIG = {
    "heads": 2,
    "blocks": 2,
    "dim": 128,
    "encoder_dim": 64,
    "encoder_layers": 2,
    "identity_dim": IDENTITY_DIM,
}
LEARNING_RATE = 1e-4


TRAIN_CONFIG = {
    "lr": LEARNING_RATE,
    "gamma": 0.99,
    "gae_lambda": 0.98,
    "clip": 0.2,
    "update_every": 64,
    "epochs": 4,
    "eval_every": 500,
    "pilot_episodes": 24000,
    "pilot_arms": ("A1", "A3"),
    "pilot_seeds": (90001, 90002),
    "formal_seeds": tuple(range(91001, 91009)),
}
