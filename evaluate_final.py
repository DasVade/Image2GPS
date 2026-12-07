"""Evaluate the locked submission and the distributed baseline on the same held-out images."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from eval_project_a import _dynamic_import, _instantiate_model, _load_checkpoint
from train_gps import ROOT, baseline_path, course_model, distances, load_pixels

def cli(label, model, prep, weights):
    args=[sys.executable,"eval_project_a.py","--model",str(model),"--preprocess",str(prep),
          "--weights",str(weights),"--csv",str(ROOT/"test.csv"),"--batch-size","16"]
    start=time.perf_counter()
    result=subprocess.run(args,text=True,capture_output=True,check=True)
    wall=time.perf_counter()-start
    (ROOT/f"cpu_{label}.txt").write_text(" ".join(args)+"\n"+result.stdout+f"wall_seconds: {wall:.3f}\n")
    print(label,result.stdout,wall,flush=True)
    return wall,float(next(line.split()[-1] for line in result.stdout.splitlines() if line.startswith("avg_distance_m:")))

@torch.inference_mode()
def main():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TORCH_HOME"]=str((ROOT/"torch_cache").resolve())
    torch.set_num_threads(4)
    test=pd.read_csv(ROOT/"manifest.csv").query("split=='test'").reset_index(drop=True)
    metrics={}
    weights_path=baseline_path()
    base=weights_path.parent
    root=Path("submission")
    for label,folder,weights in [("baseline",base,weights_path),("winner",root,root/"model.pth")]:
        wall,score=cli(label,folder/"model.py",folder/"preprocess.py",weights)
        metrics[label]={"wall_s":wall,"official_mean_m":score}
    module=_dynamic_import(str(root/"model.py"),"locked_submission")
    winner=_instantiate_model(module)
    raw=torch.load(root/"model.pth",map_location="cpu",weights_only=True)
    winner.load_state_dict(raw,strict=True)
    winner.eval()
    evaluator_model=_load_checkpoint(_instantiate_model(module),str(root/"model.pth"))
    assert all(torch.equal(a,b) for a,b in zip(winner.state_dict().values(),evaluator_model.state_dict().values()))
    prep=_dynamic_import(str(root/"preprocess.py"),"locked_preprocessing")
    blind=pd.read_csv(ROOT/"test.csv")
    blind[["Latitude","Longitude"]]=0
    blind.to_csv(ROOT/"test_blind.csv",index=False)
    xb,yb=prep.prepare_data(ROOT/"test_blind.csv")
    x,y=prep.prepare_data(ROOT/"test.csv")
    assert len(x)==len(test)==len(xb) and not yb.any() and all(torch.equal(a,b) for a,b in zip(x,xb))
    assert all(t.shape==(3,224,224) for t in x)
    baseline=course_model("cpu").eval()
    truth=test[["Latitude","Longitude"]].to_numpy()
    for label,model in [("baseline",baseline),("winner",winner)]:
        preds=np.array(sum([model.predict(x[i:i+16]) for i in range(0,len(x),16)],[]))
        assert preds.shape==truth.shape and np.isfinite(preds).all()
        err=distances(preds,truth)
        assert abs(err.mean()-metrics[label]["official_mean_m"]) < .5
        test[label+"_m"]=err
        test[label+"_lat"]=preds[:,0]
        test[label+"_lon"]=preds[:,1]
    assert metrics["winner"]["wall_s"] < 420
    test["heading"]=pd.cut((test.bearing+45)%360, bins=[0,90,180,270,360],right=False,labels=["N","E","S","W"])
    test["brightness_band"]=np.where(test.brightness<=125,"mean gray <=125","mean gray >125")
    test.to_csv(ROOT/"test_predictions.csv",index=False)
    group=test.groupby("group")[["baseline_m","winner_m"]].mean()
    metrics["better_groups"]=int((group.winner_m<group.baseline_m).sum())
    metrics["groups"]=len(group)
    metrics["per_group_means"]=group.mean().to_dict()
    metrics["checkpoint_sha256"]=hashlib.sha256((root/"model.pth").read_bytes()).hexdigest()
    metrics["zero_label_check"]=True
    (ROOT/"test_summary.json").write_text(json.dumps(metrics,indent=2))
    for field in ["region","heading","brightness_band","group"]:
        print(test.groupby(field,observed=True).agg(n=("file_name","size"),base=("baseline_m","mean"),winner=("winner_m","mean")).round(2))

if __name__=="__main__":
    main()
