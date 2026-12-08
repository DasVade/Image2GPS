"""Fit the two published MegaLoc reference galleries from campus photos."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PRETRAINED_SHA256 = "d4f9f2bcb60018f91eb6a8e061ed054fd55654e10c2569cf13841ea986ffb4f8"
ORIGIN = np.array([39.9519, -75.1915])
SCALE = np.array([111195., 111195. * np.cos(np.deg2rad(39.952))])
# Centroid of the project walkway polygon, in north/east meters from ORIGIN.
CAMPUS_CENTER = [-26.210834552732088, 7.47748088580677]


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pretrained_network(path, network):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != PRETRAINED_SHA256:
            raise ValueError("Unexpected upstream MegaLoc checkpoint (SHA-256 mismatch)")
        handle.seek(0)
        header_length, = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_length))

    selected = np.sort(np.random.default_rng(5190).choice(8448, 1536, replace=False))
    projection = {}
    for name, parameter in network.state_dict().items():
        field = header[name]
        if field["dtype"] != "F32":
            raise ValueError(f"Expected float32 for {name}")
        array = np.memmap(path, mode="c", dtype="<f4", shape=tuple(field["shape"]),
                          offset=8 + header_length + field["data_offsets"][0])
        if name.startswith("aggregator.linear."):
            projection[name.split(".")[-1]] = torch.from_numpy(array)
            array = array[selected]
        parameter.copy_(torch.from_numpy(array))
    return projection, selected


def gallery_manifest(path, multi):
    df = pd.read_csv(path)
    splits = ("train", "val", "test") if multi else ("train", "val")
    df = pd.concat([df[df.split.eq(split)] for split in splits], ignore_index=True)
    expected = 471 if multi else 395
    if len(df) != expected or not df.file_name.is_unique:
        raise ValueError(f"The packaged architecture expects {expected} distinct images")
    if multi and ("group" not in df or df.group.isna().any()):
        raise ValueError("Rebuild the original capture-group manifest with split_locations.py")
    return df


def view(batch, index, gray_transform):
    if index == 0:
        return batch
    if index == 4:
        return gray_transform(batch)
    if index == 5:
        return batch.flip((-1,))
    top, left = [(20, 0), (20, 56), (28, 28)][index - 1]
    return F.interpolate(batch[:, :, top:top+168, left:left+168], size=(224,224),
                         mode="bilinear", align_corners=False)


def fit_multiview(reference_model, net, images, df, projection, selected, device):
    # The backbone's inference parameters are stored in half precision. The full
    # upstream projection is used at fit time to form normalized 8448-D references.
    net.half().float()
    weight = projection["weight"].to(device)
    bias = projection["bias"].to(device)
    descriptors = []
    for v in range(6):
        vectors = []
        for batch in images.split(10):
            # gray_view uses only its input tensor; reuse the released transform.
            pixels = view(batch.to(device), v, reference_model.gray_view)
            raw = net.aggregator.agg(net.backbone(pixels))
            vectors.append(F.normalize(F.linear(raw, weight, bias), dim=1).cpu())
        descriptors.append(torch.cat(vectors))
    d = torch.stack(descriptors, dim=1)
    ratios = np.linalg.norm(d.numpy()[:, :, selected], axis=2)
    median_ratio = np.median(ratios, axis=0)
    whole = d[:,0].contiguous().numpy()
    intrinsic = (whole @ whole.T) * (median_ratio[0] / ratios[:,0,None])
    group = df.group.to_numpy()
    intrinsic[group[:,None] == group] = -np.inf
    state = {
        "norm_scale": torch.tensor(median_ratio[[0,4,5]], dtype=torch.float32),
        "bounds": torch.tensor(np.quantile(intrinsic.max(1), [.15,.55]), dtype=torch.float64),
        "xy": torch.from_numpy((df[["Latitude","Longitude"]].to_numpy() - ORIGIN) * SCALE),
        "map_center": torch.tensor(CAMPUS_CENTER, dtype=torch.float64),
    }
    for key, refs in (("color_refs", d[:,:4].reshape(-1,8448)), ("gray_refs", d[:,4]),
                      ("mirror_refs", d[:,5])):
        refs = refs.contiguous()
        state[key+".weight"] = (refs @ projection["weight"]).half()
        state[key+".bias"] = (refs @ projection["bias"]).float()
    return state


@torch.inference_mode()
def rebuild(args):
    multi = args.variant == "candidate-471"
    folder = HERE / args.variant
    module = load_module(folder / "model.py")
    transform = load_module(folder / "preprocess.py").TRANSFORM
    df = gallery_manifest(args.manifest, multi)
    images = []
    for path in df.file_name:
        with Image.open(path) as im:
            images.append(transform(im.convert("RGB")))
    images = torch.stack(images)
    net = module.MegaLoc(feat_dim=1536).eval()
    projection, selected = pretrained_network(args.pretrained, net)
    state = {"landmark."+k: (v.half() if v.dtype == torch.float32 else v).cpu()
             for k,v in net.state_dict().items()}
    net.to(args.device)
    if multi:
        state.update(fit_multiview(module.get_model(), net, images, df, projection, selected, args.device))
    else:
        state["gallery"] = torch.cat([net(x.to(args.device)).cpu() for x in images.split(16)])
        state["locations"] = torch.from_numpy(
            ((df[["Latitude","Longitude"]].to_numpy()-ORIGIN)*1000).astype(np.float32))
    module.get_model().load_state_dict(state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["leaderboard-395","candidate-471"])
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("experiment/manifest.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path for the rebuilt checkpoint")
    rebuild(args)
