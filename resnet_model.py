"""ResNet-18 GPS regression with an optional kernel regressor over training descriptors."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

MEAN = (39.951938629150390, -75.19157409667969)
SCALE = (0.0006589124677702785, 0.00034724801662378013)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Linear(512, 2)
        self.register_buffer("center", torch.tensor(MEAN, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(SCALE, dtype=torch.float64))
        # Fixed capacity makes the state dict directly loadable by the course evaluator.
        self.register_buffer("anchors", torch.zeros(512, 1792))
        self.register_buffer("coefficients", torch.zeros(512, 2))
        self.register_buffer("intercept", torch.zeros(2))
        self.register_buffer("anchor_count", torch.tensor(0))
        self.register_buffer("gamma", torch.tensor(1.0))
        self.register_buffer("kernel_mix", torch.tensor(0.0))

    def encode(self, x):
        net = self.encoder
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer1(x)
        descriptors = []
        for stage in (net.layer2, net.layer3, net.layer4):
            x = stage(x)
            # Keep separate summaries for the upper and lower halves of the scene.
            pooled = F.adaptive_avg_pool2d(x, (2, 1)).flatten(1)
            descriptors.append(F.normalize(pooled, dim=1))
        descriptor = F.normalize(torch.cat(descriptors, dim=1), dim=1)
        return net.fc(net.avgpool(x).flatten(1)), descriptor

    def forward(self, x):
        regression, descriptor = self.encode(x)
        count = int(self.anchor_count)
        if count:
            similarity = descriptor @ self.anchors[:count].T
            kernel = ((similarity - 1) * self.gamma).exp()
            local = self.intercept + kernel @ self.coefficients[:count]
            regression = torch.lerp(regression, local, self.kernel_mix)
        return regression.double() * self.scale + self.center

    @torch.inference_mode()
    def predict(self, batch):
        x = batch if torch.is_tensor(batch) else torch.stack(list(batch))
        return self(x.to(self.center.device)).cpu().tolist()

def get_model():
    return Model()
