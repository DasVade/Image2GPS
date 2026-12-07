"""Test one prespecified 50:50 blend on validation before opening the spatial test set."""
import json
from pathlib import Path
import pandas as pd
import torch
from resnet_model import Model as ResNet
from place_model import Model as PlaceModel
from train_gps import ROOT, distances, load_pixels

def load(cls, path):
    model = cls()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True),strict=True)
    return model.eval()

@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = pd.read_csv(ROOT/"manifest.csv").query("split=='val'").copy()
    images = load_pixels(val).to(device)
    res = load(ResNet,ROOT/"resnet.pth").to(device)
    place = load(PlaceModel,ROOT/"place.pth").to(device)
    preds = torch.cat([.5*(res(x)+place(x)) for x in images.split(12)]).cpu().numpy()
    errors = distances(preds,val[["Latitude","Longitude"]].to_numpy())
    rec = dict(variant="resnet_and_frozen_dino_equal_blend",val_m=float(errors.mean()),
               east_m=float(errors[val.region=="east"].mean()),west_m=float(errors[val.region=="west"].mean()))
    print(rec)
    (ROOT/"blend.json").write_text(json.dumps(rec,indent=2))
    best = json.loads((ROOT/"winner.json").read_text())
    if rec["val_m"] >= best["val_m"]:
        return
    # Inline both independently tested modules for the leaderboard's single model.py contract.
    def standalone(path,name):
        code = Path(path).read_text().split("def get_model():")[0]
        return code.replace("class Model(nn.Module):",f"class {name}(nn.Module):")
    wrapper = """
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
"""
    code = standalone("resnet_model.py","GPSResNet") + "\n" + standalone("place_model.py","GPSPlace") + wrapper
    Path("submission/model.py").write_text(code)
    state = {prefix+"."+k:v.cpu() for prefix,module in [("resnet",res),("place",place)] for k,v in module.state_dict().items()}
    torch.save(state,"submission/model.pth")
    (ROOT/"winner.json").write_text(json.dumps(dict(**rec,implementation="ensemble"),indent=2))
    val.assign(error_m=errors).to_csv(ROOT/"validation_blend.csv",index=False)

if __name__=="__main__":
    main()
