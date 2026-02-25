EPOCHS = 900
BATCH_SIZE = 1         ## For CPU
LR_G = 2e-4
LR_D = 5e-5
LAMBDA_L1 = 80         ## 40
LAMBDA_PERC = 10       ## LAMBDA_L1 = 50
LAMBDA_EDGE = 20       ## LAMBDA_L1 = 80
IMAGE_SIZE = 256

BASE_CHANNELS = 32     ## 影响速度的核心
NUM_WORKERS = 0        ## windows / cpu 必须

DATA_PATH = "data/train"
SAVE_DIR = "./checkpoints"

IS_PRETRAIN = True
DEVICE = "cpu"

MODEL_PATH = "./checkpoints/latest.pth"
INPUT_IMAGE = "data/test/f1-001-01.jpg"
OUTPUT_IMAGE = "data/test/result.jpg"
