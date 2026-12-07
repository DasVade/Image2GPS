"""Compare full retraining to updating only the original ResNet kernel with weaker GPS labels."""
from pathlib import Path
import json
import shutil
import torch
import pandas as pd
from eval_project_a import _dynamic_import
from train_gps import ROOT,load_pixels,distances,encode

@torch.inference_mode()
def main():
    device="cuda" if torch.cuda.is_available() else "cpu"
    frame=pd.read_csv(ROOT/"manifest.csv")
    train=frame[frame.split=="train"]
    val=frame[frame.split=="val"]
    x,vx=[load_pixels(f).to(device) for f in (train,val)]
    truth=val[["Latitude","Longitude"]].to_numpy()
    prev=Path("../submission").resolve()
    original=_dynamic_import(str(prev/"model.py"),"original_submission").Model().to(device)
    original.load_state_dict(torch.load(prev/"model.pth",weights_only=True,map_location=device))
    original.eval()
    resnet=original.resnet
    _,anchors=encode(resnet,x)
    _,features=encode(resnet,vx)
    base_dino=torch.cat([original.place(batch) for batch in vx.split(12)])
    gps=torch.from_numpy(train[["Latitude","Longitude"]].to_numpy()).to(device)
    labels=((gps-resnet.center)/resnet.scale).double()
    gamma=float(resnet.gamma)
    K=((anchors@anchors.T).double().sub(1)*gamma).exp()
    is_new=torch.tensor(train.source.str.contains("211213").to_numpy(),device=device)
    assert is_new.any() and len(train)<=len(resnet.anchors) and float(resnet.kernel_mix)==1
    best=json.loads((ROOT/"winner.json").read_text())
    records=[]
    for strength in [.2,1.0]:
        w=torch.where(is_new,torch.tensor(strength,device=device,dtype=torch.float64),1.)
        offset=(w[:,None]*labels).sum(0)/w.sum()
        matrix=K.clone()
        matrix.diagonal().add_(.04/w)
        beta=torch.linalg.solve(matrix,labels-offset).float()
        n=len(train)
        resnet.anchors[:n].copy_(anchors)
        resnet.coefficients[:n].copy_(beta)
        resnet.anchor_count.fill_(n)
        resnet.intercept.copy_(offset)
        kernel=((features@anchors.T-1)*gamma).exp()
        res_gps=(resnet.intercept+kernel@beta).double()*resnet.scale+resnet.center
        pred=(res_gps+base_dino)*.5
        e=distances(pred.cpu().numpy(),truth)
        rec=dict(variant=f"updated_resnet_kernel_weight_{strength}_original_dino",val_m=float(e.mean()),
                 east_m=float(e[val.region=="east"].mean()),west_m=float(e[val.region=="west"].mean()))
        records.append(rec)
        if rec["val_m"]<best["val_m"]:
            best=dict(**rec,implementation="ensemble")
            shutil.copyfile(prev/"model.py","submission/model.py")
            torch.save(original.state_dict(),"submission/model.pth")
            (ROOT/"winner.json").write_text(json.dumps(best,indent=2))
    pd.DataFrame(records).to_csv(ROOT/"weak_label_validation.csv",index=False)
    print("Weak-label results",records,"locked candidate",best,flush=True)

if __name__=="__main__":
    main()
