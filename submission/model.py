"""ResNet-18 GPS regression with an optional kernel regressor over training descriptors."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

MEAN = (39.951938629150390, -75.19157409667969)
SCALE = (0.0006589124677702785, 0.00034724801662378013)

class GPSResNet(nn.Module):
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


"""DINOv2 ViT-S/14 image encoder and a training-set visual location regressor."""
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.qkv = nn.Linear(384, 1152)
        self.proj = nn.Linear(384, 384)
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.fc1 = nn.Linear(384, 1536)
        self.fc2 = nn.Linear(1536, 384)
        self.ls1 = nn.Parameter(torch.ones(384))
        self.ls2 = nn.Parameter(torch.ones(384))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b,n,3,6,64).permute(2,0,3,1,4).unbind(0)
        attn = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,384)
        x = x + self.proj(attn) * self.ls1
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)))) * self.ls2

class GPSPlace(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3,384,14,14)
        self.cls = nn.Parameter(torch.zeros(1,1,384))
        self.position = nn.Parameter(torch.zeros(1,257,384))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(384,eps=1e-6)
        self.register_buffer("anchors",torch.zeros(512,1920))
        self.register_buffer("coefficients",torch.zeros(512,2))
        self.register_buffer("locations",torch.zeros(512,2))
        self.register_buffer("center",torch.zeros(2,dtype=torch.float64))
        self.register_buffer("count",torch.tensor(0))
        self.register_buffer("gamma",torch.tensor(4.0))
        self.register_buffer("temperature",torch.tensor(32.0))
        self.register_buffer("retrieval_mix",torch.tensor(0.0))

    def describe(self, image):
        patches = self.patch(image).flatten(2).transpose(1,2)
        x = torch.cat([self.cls.expand(len(image),-1,-1),patches],1) + self.position
        features = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in (7,11):
                tokens = F.normalize(self.norm(x)[:,1:],dim=-1)
                strips = tokens.reshape(len(x),2,128,384).mean(dim=2).flatten(1)
                features.append(F.normalize(strips,dim=1))
        features.append(F.normalize(self.norm(x)[:,0],dim=1))
        return F.normalize(torch.cat(features,dim=1),dim=1)

    def from_features(self, features):
        n = int(self.count)
        score = features @ self.anchors[:n].T
        ridge = ((score-1)*self.gamma).exp() @ self.coefficients[:n]
        retrieval = (score*self.temperature).softmax(1) @ self.locations[:n]
        offset = torch.lerp(ridge,retrieval,self.retrieval_mix)
        return self.center + offset.double()/1000

    def forward(self, x):
        return self.from_features(self.describe(x))

    @torch.inference_mode()
    def predict(self, batch):
        x = batch if torch.is_tensor(batch) else torch.stack(list(batch))
        return self(x.to(self.center.device)).cpu().tolist()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = GPSResNet()
        self.place = GPSPlace()

    def forward(self, x):
        return (self.resnet(x) + self.place(x)) / 2

    @torch.inference_mode()
    def predict(self, batch):
        x = batch if torch.is_tensor(batch) else torch.stack(list(batch))
        return self(x.to(self.resnet.center.device)).cpu().tolist()

def get_model():
    return Model()
