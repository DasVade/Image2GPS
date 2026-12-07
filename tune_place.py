"""Adapt the final three visual-transformer blocks using GPS and capture-group supervision."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from train_place import initialize
from train_gps import ROOT, SEED, load_pixels, distances, predict_kernel

def prefix(model, x):
    patches = model.patch(x).flatten(2).transpose(1,2)
    tokens = torch.cat([model.cls.expand(len(x),-1,-1),patches],1) + model.position
    for block in model.blocks[:9]:
        tokens = block(tokens)
    return tokens

def main():
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic=True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(ROOT/"manifest.csv")
    train,val = [df[df.split==s].reset_index(drop=True) for s in ("train","val")]
    x,vx = load_pixels(train).to(device),load_pixels(val).to(device)
    model = initialize().to(device)
    model.requires_grad_(False)
    model.blocks[9:].requires_grad_(True)
    gps = torch.from_numpy(train[["Latitude","Longitude"]].to_numpy()).to(device)
    model.center.copy_(gps.mean(0))
    labels = ((gps-model.center)*1000).float()
    val_true = val[["Latitude","Longitude"]].to_numpy()
    group_names,group_nums = np.unique(train.group,return_inverse=True)
    group = torch.from_numpy(group_nums).to(device)
    reg = nn.Linear(384,2).to(device)
    sites = nn.Linear(384,len(group_names)).to(device)
    opt = torch.optim.AdamW([{"params":model.blocks[9:].parameters(),"lr":.000035},{"params":list(sites.parameters())+list(reg.parameters()),"lr":.0007}],weight_decay=.02)
    with torch.no_grad():
        tokens = torch.cat([prefix(model,batch) for batch in x.split(12)])
        flipped = torch.cat([prefix(model,batch.flip((-1,))) for batch in x.split(12)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.000004)
    records = []
    best = json.loads((ROOT/"winner.json").read_text())
    for epoch in range(1,21):
        for idx in torch.randperm(len(x),device=device).split(24):
            t = (tokens if torch.rand(()).item() < .5 else flipped)[idx]
            for block in model.blocks[9:]:
                t = block(t)
            cls = model.norm(t)[:,0]
            loss = F.smooth_l1_loss(reg(cls),labels[idx],beta=.4)+.18*F.cross_entropy(sites(cls),group[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.blocks[9:].parameters(),2)
            opt.step()
        schedule.step()
        if epoch not in [3,8,14,20]:
            continue
        with torch.no_grad():
            def features(inp):
                return torch.cat([model.describe(b) for b in inp.split(12)])
            anchors, query = features(x), features(vx)
            n = len(anchors)
            model.anchors[:n].copy_(anchors)
            model.locations[:n].copy_(labels)
            model.count.fill_(n)
            for gamma,penalty in [(3,.02),(8,.04)]:
                _, _, coef = predict_kernel(anchors,query,labels,gamma,penalty)
                model.coefficients[:n].copy_(coef)
                model.gamma.fill_(gamma)
                for mix in (0,.5,1):
                    model.retrieval_mix.fill_(mix)
                    model.temperature.fill_(48)
                    pred = model.from_features(query).cpu().numpy()
                    errors = distances(pred,val_true)
                    rec = dict(variant=f"adapted_place_e{epoch}_g{gamma}_nn{mix}",val_m=float(errors.mean()),
                               east_m=float(errors[val.region=="east"].mean()),west_m=float(errors[val.region=="west"].mean()))
                    records.append(rec)
                    if rec["val_m"] < best["val_m"]:
                        best = dict(**rec,implementation="place_model.py")
                        torch.save(model.state_dict(),"submission/model.pth")
                        shutil.copyfile("place_model.py","submission/model.py")
                        (ROOT/"winner.json").write_text(json.dumps(best,indent=2))
                        val.assign(error_m=errors).to_csv(ROOT/"validation_adapted.csv",index=False)
            print(epoch,"best validation",best,flush=True)
    pd.DataFrame(records).to_csv(ROOT/"validation_adapted_models.csv",index=False)

if __name__=="__main__":
    main()
