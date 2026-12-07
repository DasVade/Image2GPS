"""Run from this version's directory, using the course CPU runtime after model selection."""
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from eval_project_a import _dynamic_import,_load_checkpoint,_instantiate_model, _haversine_m

root=Path("experiment")
test=pd.read_csv(root/"manifest.csv").query("split=='test'").copy()
true_y=test[["Latitude","Longitude"]].to_numpy()
original_summary=json.loads(Path("../experiment/test_summary.json").read_text())
assert hashlib.sha256(Path("../submission/model.pth").read_bytes()).hexdigest()==original_summary["checkpoint_sha256"]
metrics={}
for label,folder in (("previous",Path("../submission")),("new",Path("submission"))):
    command=[sys.executable,"eval_project_a.py","--model",str(folder/"model.py"),"--preprocess",str(folder/"preprocess.py"),"--weights",str(folder/"model.pth"),"--csv","experiment/test.csv","--batch-size","16"]
    t=time.monotonic()
    process=subprocess.run(command,check=True,capture_output=True,text=True)
    runtime=time.monotonic()-t
    (root/(label+"_cpu.txt")).write_text(process.stdout+f"\nwall_seconds: {runtime:.3f}\ntorch: {torch.__version__}\n")
    official=float(next(s.split()[-1] for s in process.stdout.splitlines() if s.startswith("avg_distance_m:")))
    module=_dynamic_import(str(folder/"model.py"),label+"_model")
    pre=_dynamic_import(str(folder/"preprocess.py"),label+"_prep")
    model=_instantiate_model(module)
    sd=torch.load(folder/"model.pth",map_location="cpu",weights_only=True)
    model.load_state_dict(sd,strict=True)
    model.eval()
    local=_load_checkpoint(_instantiate_model(module),str(folder/"model.pth"))
    for k,v in model.state_dict().items():assert torch.equal(v,local.state_dict()[k])
    x,y=pre.prepare_data(root/"test.csv")
    if label=="new":
        blind=pd.read_csv(root/"test.csv").assign(Latitude=0,Longitude=0)
        blind.to_csv(root/"test_blind.csv",index=False)
        bx,by=pre.prepare_data(root/"test_blind.csv")
        assert not by.any() and all(torch.equal(i,j) for i,j in zip(x,bx)) and len(bx)==len(x)
    preds=np.asarray(sum([model.predict(x[i:i+16]) for i in range(0,len(x),16)],[]))
    assert preds.shape==true_y.shape==(76,2)
    errors=np.asarray([_haversine_m(p,a) for p,a in zip(preds,true_y)])
    assert abs(errors.mean()-official)<.01
    test[label+"_m"]=errors
    metrics[label]=dict(official_m=official,wall_s=round(runtime,3),east_m=float(errors[test.region=="east"].mean()),west_m=float(errors[test.region=="west"].mean()))
    print(label,metrics[label],flush=True)
assert metrics["new"]["wall_s"]<420
test.to_csv(root/"test_comparison.csv",index=False)
g=test.groupby("group")[["previous_m","new_m"]].mean()
metrics["groups_improved"]=int((g.new_m<g.previous_m).sum())
metrics["photos_improved"]=int((test.new_m<test.previous_m).sum())
metrics["new_checkpoint_sha256"]=hashlib.sha256(Path("submission/model.pth").read_bytes()).hexdigest()
(root/"comparison.json").write_text(json.dumps(metrics,indent=2))
