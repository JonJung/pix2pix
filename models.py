import torch
import torch.nn as nn


class UNetBlock(nn.Module):
    def __init__(self, in_c, out_c, down = True, use_bn = True):
        # super(UNetBlock, self).__init__()
        super().__init__()
        layers = []
        if down:
            layers.append(nn.Conv2d(in_c, out_c, 4, 2, 1, bias=False))
        else:
            layers.append(nn.ConvTranspose2d(in_c, out_c, 4, 2, 1, bias=False))

        if use_bn:
            # layers.append(nn.BatchNorm2d(out_c))
            # Pix2Pix官方也是InstanceNorm。人脸素描任务更稳定。
            layers.append(nn.InstanceNorm2d(out_c))
        layers.append(nn.LeakyReLU(0.2, inplace=True)) if down else layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

## U-Net Generator（精简、CPU 友好）, base=32 是CPU 的关键（官方是 64，CPU 会慢一倍）
class UNetGenerator(nn.Module):
    def __init__(self, in_c=3, out_c=3, base=32):
        super().__init__()

        # Encoder
        self.d1 = UNetBlock(in_c, base, down=True, use_bn=False)
        self.d2 = UNetBlock(base, base * 2)
        self.d3 = UNetBlock(base * 2, base * 4)
        self.d4 = UNetBlock(base * 4, base * 8)

        # Bottleneck
        self.bottleneck = nn.Conv2d(base * 8, base * 8, 4, 2, 1)

        # Decoder
        self.u4 = UNetBlock(base * 8, base * 8, down=False)
        self.u3 = UNetBlock(base * 16, base * 4, down=False)
        self.u2 = UNetBlock(base * 8, base * 2, down=False)
        self.u1 = UNetBlock(base * 4, base, down=False)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(base * 2, out_c, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        b = self.bottleneck(d4)
        u4 = self.u4(b)
        u3 = self.u3(torch.cat([u4, d4], 1))
        u2 = self.u2(torch.cat([u3, d3], 1))
        u1 = self.u1(torch.cat([u2, d2], 1))
        return self.final(torch.cat([u1, d1], 1))


## PatchGAN 判别器（70×70）
class PatchDiscriminator(nn.Module):
    def __init__(self, in_c=6, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, base, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base * 2, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base * 4, 1, 4, 1, 1, bias=False),
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, y], 1))