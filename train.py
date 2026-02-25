import torch
from torch.utils.data import DataLoader
from config import NUM_WORKERS
from models import UNetGenerator, PatchDiscriminator
from dataset import Pix2PixDataset
import losses
import config
import os


is_pretrain = config.IS_PRETRAIN
device = torch.device(config.DEVICE)

os.makedirs(config.SAVE_DIR, exist_ok=True)
# latest_path = os.path.join(config.SAVE_DIR, "latest.pth")
latest_path = config.MODEL_PATH

dataset = Pix2PixDataset(config.DATA_PATH)
loader = DataLoader(dataset,
                    batch_size=config.BATCH_SIZE,
                    shuffle=True,
                    num_workers=NUM_WORKERS)

G = UNetGenerator(base = config.BASE_CHANNELS).to(device)
D = PatchDiscriminator(base = config.BASE_CHANNELS).to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=config.LR_G, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=config.LR_D, betas=(0.5, 0.999))

start_epoch = 1
if is_pretrain:
    if os.path.exists(latest_path):
        checkpoint = torch.load(latest_path, map_location=device)
        G.load_state_dict(checkpoint["G"])
        D.load_state_dict(checkpoint["D"])
        start_epoch = checkpoint["epoch"]
        print(f"Resuming from epoch {start_epoch}")

criterion_GAN = torch.nn.MSELoss()
criterion_L1 = torch.nn.L1Loss()
# perceptual_loss = losses.VGGPerceptualLoss()
# sobel_loss = losses.SobelLoss()
laplacian_loss = losses.LaplacianLoss()

for epoch in range(start_epoch, config.EPOCHS + 1):
    for i, (A, B) in enumerate(loader):
        A, B = A.to(device), B.to(device)

        # ------ Train D ------
        fake_B = G(A)
        D_real = D(A, B)
        D_fake = D(A, fake_B.detach())
        loss_D = (criterion_GAN(D_real, torch.ones_like(D_real)) + criterion_GAN(D_fake, torch.zeros_like(D_fake))) * 0.5

        opt_D.zero_grad()   ## 梯度清零，防止累积
        loss_D.backward()   ## 反向传播计算梯度
        opt_D.step()        ## 根据梯度更新参数

        # ------ Train G ------
        D_fake = D(A, fake_B)
        loss_G = criterion_GAN(D_fake, torch.ones_like(D_fake))
        loss_L1 = criterion_L1(fake_B, B) * config.LAMBDA_L1
        lap_loss = laplacian_loss(fake_B, B) * config.LAMBDA_EDGE
        loss_G_total = loss_G + loss_L1 + lap_loss

        opt_G.zero_grad()
        loss_G_total.backward()
        opt_G.step()

        if i % 5 == 0:
            print(f"[{epoch}/{config.EPOCHS}] "
                  f"D: {loss_D.item():.3f} "
                  f"G: {loss_G_total.item():.3f}")
    if epoch % 5 == 0:
        save_path = os.path.join(config.SAVE_DIR, f"epoch_{epoch}.pth")
        torch.save({"epoch": epoch, "G": G.state_dict(), "D": D.state_dict()}, save_path)
        torch.save({"epoch": epoch, "G": G.state_dict(), "D": D.state_dict()}, latest_path)
        print(f"Model saved at epoch {epoch}")