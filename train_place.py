"""Fit kernel ridge and soft nearest-neighbour GPS prediction on frozen place descriptors."""
import json
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.nn import functional as F
from train_gps import ROOT, distances, load_pixels, predict_kernel
from place_model import Model

def initialize():
    model = Model()
    sd = torch.load(ROOT/"dinov2_vits14_pretrain.pth",map_location="cpu",weights_only=True)
    positions = sd.pop("pos_embed")
    patches = positions[:,1:].transpose(1,2).reshape(1,384,37,37)
    resized = F.interpolate(patches,scale_factor=(16.1/37,16.1/37),mode="bicubic",align_corners=False)
    params = {"cls":sd.pop("cls_token"),"position":torch.cat([positions[:,:1],resized.flatten(2).transpose(1,2)],1)}
    sd.pop("mask_token")
    for name,weight in sd.items():
        for old,new in [("patch_embed.proj.","patch."),("attn.",""),("mlp.",""),("ls1.gamma","ls1"),("ls2.gamma","ls2")]:
            name = name.replace(old,new)
        params[name]=weight
    assert set(params)==set(dict(model.named_parameters()))
    model.load_state_dict({**model.state_dict(),**params},strict=True)
    return model.eval()

@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(ROOT/"manifest.csv")
    train, val = [df[df.split==s].copy() for s in ["train","val"]]
    model = initialize().to(device)
    def encode(frame):
        return torch.cat([model.describe(batch.to(device)) for batch in load_pixels(frame).split(12)])
    all_feat, val_feat = encode(train), encode(val)
    val_truth = val[["Latitude","Longitude"]].to_numpy()
    records = []
    best = float("inf")
    for source in ("course","combined"):
        subset = (train.source=="course").to_numpy() if source=="course" else np.ones(len(train),dtype=bool)
        feat = all_feat[torch.from_numpy(subset).to(device)]
        gps = torch.tensor(train.loc[subset,["Latitude","Longitude"]].to_numpy(),device=device)
        model.center.copy_(gps.mean(dim=0))
        labels = ((gps-model.center)*1000).float()
        n = len(gps)
        model.count.fill_(n)
        model.anchors[:n].copy_(feat)
        model.locations[:n].copy_(labels)
        for gamma,penalty in [(3,.02),(8,.04),(16,.04)]:
            _,offset,coef = predict_kernel(feat,val_feat,labels,gamma,penalty)
            assert offset.abs().max()<.0001
            model.coefficients[:n].copy_(coef)
            model.gamma.fill_(gamma)
            for mix,temp in [(0,32),(.5,48),(1,32),(1,64)]:
                model.retrieval_mix.fill_(mix)
                model.temperature.fill_(temp)
                prediction = model.from_features(val_feat).cpu().numpy()
                errors = distances(prediction,val_truth)
                tag = f"dino_{source}_g{gamma}_ridge{penalty}_nn{mix}_temp{temp}"
                record=dict(variant=tag,val_m=float(errors.mean()),east_m=float(errors[val.region=="east"].mean()),west_m=float(errors[val.region=="west"].mean()))
                records.append(record)
                if record["val_m"] < best:
                    best = record["val_m"]
                    torch.save(model.state_dict(),ROOT/"place.pth")
                    (ROOT/"selected_place.json").write_text(json.dumps(record,indent=2))
                    val.assign(error_m=errors).to_csv(ROOT/"validation_place.csv",index=False)
    table = pd.DataFrame(records)
    table.to_csv(ROOT/"validation_place_models.csv",index=False)
    print(table.sort_values("val_m").head().to_string(index=False))
    resnet = json.loads((ROOT/"selected.json").read_text())
    place = json.loads((ROOT/"selected_place.json").read_text())
    if place["val_m"] < resnet["val_m"]:
        winner,src,weights = place,"place_model.py","place.pth"
    else:
        winner,src,weights = resnet,"resnet_model.py","resnet.pth"
    shutil.copyfile(src,"submission/model.py")
    shutil.copyfile(ROOT/weights,"submission/model.pth")
    (ROOT/"winner.json").write_text(json.dumps(dict(**winner,implementation=src),indent=2))
    print("Locked for final test:",winner)

if __name__=="__main__":
    main()
