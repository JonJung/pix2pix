import torch
from models import UNetGenerator
import numpy as np
import cv2
import config


device = torch.device(config.DEVICE)

# 加载模型
G = UNetGenerator(base=config.BASE_CHANNELS).to(device)
checkpoint = torch.load(config.MODEL_PATH)
G.load_state_dict(checkpoint['G'])
G.eval()

# 读取图片, 预处理
img = cv2.imread(config.INPUT_IMAGE)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (config.IMAGE_SIZE, config.IMAGE_SIZE))
tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 127.5 - 1
tensor = tensor.unsqueeze(0).to(device)

# 推理
with torch.no_grad():
    fake = G(tensor)
fake = fake.squeeze(0).cpu().permute(1, 2, 0).numpy()
fake = (fake + 1) * 127.5
fake = fake.clip(0, 255).astype(np.uint8)

cv2.imwrite(config.OUTPUT_IMAGE, cv2.cvtColor(fake, cv2.COLOR_RGB2BGR))

print("Saved to ", config.OUTPUT_IMAGE)

