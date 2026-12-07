"""Fit on the frozen training manifest. Compare and select checkpoints using validation only."""
import argparse
from pathlib import Path
import json
import math
import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from resnet_model import Model
from submission.preprocess import TRANSFORM

ROOT = Path("experiment")
def baseline_path():
    override = os.environ.get("IMAGE2GPS_BASELINE")
    if override:
        return Path(override).expanduser().resolve()
    local = Path("course/baseline/model.pth")
    if local.is_file():
        return local
    for checkpoint in sorted(Path(".").glob("tested*/*/model.pth")):
        return checkpoint
    raise FileNotFoundError("Set IMAGE2GPS_BASELINE or place the course weights in course/baseline/model.pth.")


SEED = 5190

def distances(preds, truth):
    a, b = np.deg2rad(preds), np.deg2rad(truth)
    delta = a - b
    h = np.sin(delta[:,0]/2)**2 + np.cos(a[:,0])*np.cos(b[:,0])*np.sin(delta[:,1]/2)**2
    return 12742000*np.arcsin(np.sqrt(np.clip(h,0,1)))

def course_model(device):
    model = Model()
    sd = torch.load(baseline_path(), weights_only=True, map_location="cpu")
    model.encoder.load_state_dict({k.removeprefix("backbone.backbone."):v for k,v in sd.items()},strict=True)
    return model.to(device)

def load_pixels(df):
    tensors = []
    for path in df.file_name:
        with Image.open(path) as image:
            tensors.append(TRANSFORM(image.convert("RGB")))
    return torch.stack(tensors)

@torch.no_grad()
def encode(model, x):
    model.eval()
    batches = [model.encode(batch) for batch in x.split(32)]
    return [torch.cat(items) for items in zip(*batches)]

def predict_kernel(train_feat, val_feat, labels, gamma, penalty):
    similarities = (train_feat @ train_feat.T).double()
    matrix = ((similarities - 1)*gamma).exp()
    matrix.diagonal().add_(penalty)
    offset = labels.mean(0)
    coef = torch.linalg.solve(matrix, (labels-offset).double()).float()
    val_kernel = ((val_feat @ train_feat.T - 1)*gamma).exp()
    return offset + val_kernel @ coef, offset, coef

class Validation:
    def __init__(self, df, x, device):
        self.df = df
        self.x = x
        self.truth = df[["Latitude","Longitude"]].to_numpy()
        self.device = device
        self.best = math.inf
        self.records = []

    def score(self, name, model, data, train_y, kernels=True):
        val_reg, val_feat = encode(model, self.x)
        def record(tag, norm_pred, params=None):
            deg = (norm_pred.double()*model.scale + model.center).detach().cpu().numpy()
            errors = distances(deg, self.truth)
            metrics = {"variant":tag,"val_m":float(errors.mean())}
            for region in ["east","west"]:
                metrics[region+"_m"] = float(errors[self.df.region == region].mean())
            self.records.append(metrics)
            if metrics["val_m"] < self.best:
                self.best = metrics["val_m"]
                model.anchor_count.zero_()
                if params:
                    n = len(train_y)
                    offset, coef, gamma, mix, feat = params
                    model.anchors[:n].copy_(feat)
                    model.coefficients[:n].copy_(coef)
                    model.anchor_count.fill_(n)
                    model.intercept.copy_(offset)
                    model.gamma.fill_(gamma)
                    model.kernel_mix.fill_(mix)
                torch.save(model.state_dict(), ROOT/"resnet.pth")
                (ROOT/"selected.json").write_text(json.dumps(metrics,indent=2))
                detail = self.df.copy()
                detail["error_m"] = errors
                detail.to_csv(ROOT/"validation_selected.csv",index=False)
            if tag == "course_checkpoint":
                detail = self.df.copy()
                detail["error_m"] = errors
                detail.to_csv(ROOT/"validation_baseline.csv",index=False)
        record(name, val_reg)
        if kernels:
            _, feat = encode(model, data)
            for gamma,penalty in [(4,.04),(12,.06)]:
                kp, offset, coef = predict_kernel(feat,val_feat,train_y,gamma,penalty)
                for mix in [0.5,1.0]:
                    record(f"{name}_kernel{gamma}_mix{mix}",torch.lerp(val_reg,kp,mix),(offset,coef,gamma,mix,feat))
        # Training uses only the visual regression head; checkpoints carry their chosen kernel.
        model.anchor_count.zero_()

def augment(batch, strong):
    if strong:
        h = random.randint(196,224)
        w = random.randint(196,224)
        y = random.randint(0,224-h)
        x = random.randint(0,224-w)
        batch = F.interpolate(batch[:,:,y:y+h,x:x+w],size=(224,224),mode="bilinear",align_corners=False)
        gain = torch.empty(len(batch),1,1,1,device=batch.device).uniform_(.78,1.22)
        batch = batch * gain + torch.empty_like(gain).uniform_(-.30,.30)
    if random.random() < .5:
        batch = batch.flip((-1,))
    return batch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=18)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    frame = pd.read_csv(ROOT/"manifest.csv")
    train, dev = [frame[frame.split == s].reset_index(drop=True) for s in ("train","val")]
    x, vx = load_pixels(train).to(device), load_pixels(dev).to(device)
    model = course_model(device)
    y = ((torch.from_numpy(train[["Latitude","Longitude"]].to_numpy()).to(device) - model.center) / model.scale).float()
    validate = Validation(dev,vx,device)
    mask = torch.tensor((train.source=="course").to_numpy(),device=device)
    validate.score("course_checkpoint",model,x[mask],y[mask])
    validate.score("fixed_encoder_all_training",model,x,y)
    print("Validation, fixed encoder:", sorted(validate.records,key=lambda r:r["val_m"])[:2], flush=True)
    for mode in ("finetune","finetune_augmented"):
        random.seed(SEED)
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = course_model(device)
        optim = torch.optim.AdamW([{"params":model.encoder.fc.parameters(),"lr":.001},
            {"params":[p for n,p in model.encoder.named_parameters() if not n.startswith("fc.")],"lr":.00012}],weight_decay=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim,args.epochs,eta_min=.000008)
        for epoch in range(1,args.epochs+1):
            model.train()
            for idx in torch.randperm(len(x),device=device).split(24):
                inputs = augment(x[idx],mode.endswith("augmented"))
                prediction = model.encoder(inputs)
                loss = F.smooth_l1_loss(prediction,y[idx],beta=.6)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            schedule.step()
            if epoch in {2,5,10,args.epochs}:
                validate.score(f"{mode}_e{epoch}",model,x,y)
                print(mode,epoch,"validation best",round(validate.best,2),flush=True)
    pd.DataFrame(validate.records).to_csv(ROOT/"validation_models.csv",index=False)

if __name__ == "__main__":
    main()
