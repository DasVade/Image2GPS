"""Freeze splits using only acquisition metadata, before fitting or scoring any model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

ROOT = Path("experiment")
df = pd.read_csv(ROOT / "inventory.csv")
north = (df.Latitude - 39.95).to_numpy() * 111195
east = (df.Longitude + 75.194).to_numpy() * 111195 * np.cos(np.deg2rad(39.952))
distance = cdist(np.column_stack([north,east]), np.column_stack([north,east]))
dates = pd.to_datetime(df.taken, format="%Y:%m:%d %H:%M:%S")
seconds = dates.astype("int64").to_numpy() / 1e9
same_session = df.source.to_numpy()[:,None] == df.source.to_numpy()[None,:]
# Keep nearly identical positions and consecutive rotating shots together even with GPS jitter.
adjacent = (distance <= 6) | (same_session & (np.abs(seconds[:,None]-seconds) <= 5) & (distance <= 14))
_, group = connected_components(adjacent, directed=False)
df["group"] = group
df["region"] = np.where(df.Longitude >= -75.1912, "east", "west")
fixed = np.unique(group[df.source == "course"])
eligible = np.setdiff1d(np.unique(group), fixed)
region_counts = pd.crosstab(group, df.region).to_numpy()
group_size = region_counts.sum(1)
print("Groups",len(group_size),"largest",sorted(group_size)[-10:],"fixed",fixed)
rng = np.random.default_rng(5190)
n_eval = max(2,round(len(eligible)*.18))
best = None
for _ in range(12000):
    order = rng.permutation(eligible)
    assignments = [order[:n_eval], order[n_eval:2*n_eval]]
    loss = sum(np.abs(region_counts[g].sum(0)/region_counts.sum(0)-.18).sum() for g in assignments)
    # Spread all three sets across the footprint, including sparse southern walkways.
    for ids in assignments:
        for mask in [north < 155, north >= 220]:
            loss += abs(np.isin(group[mask],ids).mean() - .18)
    if best is None or loss < best[0]:
        best = loss, assignments
dev, test = best[1]
df["split"] = np.select([np.isin(group,dev),np.isin(group,test)],["val","test"],default="train")
df.to_csv(ROOT / "manifest.csv",index=False)
for split, subset in df.groupby("split"):
    local = subset[["file_name","Latitude","Longitude"]].copy()
    local["file_name"] = local.file_name.map(lambda f: str(Path(f).relative_to(ROOT)))
    local.to_csv(ROOT / (split + ".csv"),index=False)
print(df.groupby(["split","region"]).size())
print(df.groupby("split").group.nunique())
min_sep = float(distance[df.split.to_numpy()[:,None] != df.split.to_numpy()[None,:]].min())
print("Minimum separation across splits:",min_sep)
assert min_sep > 6 and (df[df.source=="course"].split=="train").all()
(ROOT / "split_info.json").write_text(json.dumps(dict(seed=5190, regional_boundary_longitude=-75.1912, minimum_separation_m=min_sep, counts=df.split.value_counts().to_dict(), groups=df.groupby("split").group.nunique().to_dict()),indent=2))
