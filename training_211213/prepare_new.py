"""Run from project root. Preserve prior splits and audit verified and weak labels separately."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib
import shutil
import json
import io
import numpy as np
import pandas as pd
from scipy.fft import dctn
from PIL import Image,ImageOps
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_photos import coordinate

root=Path.cwd()
version=root/"training_211213"
exp=version/"experiment"
newphotos=exp/"new_photos"
newphotos.mkdir(parents=True,exist_ok=True)
(version/"submission").mkdir(exist_ok=True)
archive=next((root/"图片").glob("*211213*.zip"))
old=pd.read_csv(root/"experiment/manifest.csv")

def link(target, original):
    if not target.exists():
        target.symlink_to(original,target_is_directory=original.is_dir())

for name in ["photos","dinov2_vits14_pretrain.pth","torch_cache"]:
    link(exp/name,root/"experiment"/name)
if (root/"course").is_dir():
    link(version/"course", root/"course")
else:
    for baseline in root.glob("tested baseline-*"):
        if baseline.is_dir():
            link(version/baseline.name, baseline)
for name in ["train_gps.py","train_place.py","tune_place.py","select_ensemble.py","resnet_model.py","place_model.py","eval_project_a.py"]:
    link(version/name,root/name)
shutil.copyfile(root/"submission/preprocess.py",version/"submission/preprocess.py")
for name in ["val.csv","test.csv"]:
    shutil.copyfile(root/"experiment"/name,exp/name)

def signature(rgb):
    luma=np.asarray(rgb.convert("L").resize((32,32),Image.Resampling.LANCZOS)).astype(float)
    freq=dctn(luma,type=2,norm="ortho")[:8,:8]
    h=int.from_bytes(np.packbits(freq>np.median(freq)).tobytes(),"big")
    tiny=np.asarray(rgb.resize((48,48),Image.Resampling.BILINEAR)).astype(np.int16)
    return h,tiny

def rgb224(image):
    return ImageOps.exif_transpose(image).convert("RGB").resize((224,224),Image.Resampling.BILINEAR)

def entry(name,rgb):
    digest=hashlib.sha256(rgb.tobytes()).hexdigest()
    return name,digest,*signature(rgb)

def match(item, bank):
    for name,digest,h,rgb in bank:
        if digest==item[1]:return name,"pixel_duplicate"
    for name,digest,h,rgb in bank:
        if (h^item[2]).bit_count()<=6 and np.abs(rgb-item[3]).mean()<=8:
            return name,"near_duplicate"
    return "",""

labeled=[];unlabeled=[]
for row in old.itertuples():
    with Image.open(row.file_name) as im:labeled.append(entry(row.source+"/"+row.original,im))
for token in ["060352","180813"]:
    zpath=next((root/"图片").glob("*"+token+"*.zip"))
    with ZipFile(zpath) as z:
        visited=set()
        for m in z.infolist():
            if (m.CRC,m.file_size) in visited:continue
            visited.add((m.CRC,m.file_size))
            with z.open(m) as f,Image.open(f) as im:
                unlabeled.append(entry(zpath.stem+"/"+m.filename,rgb224(im)))

cols=["Latitude","Longitude"]
scale=np.array([111195,111195*np.cos(np.deg2rad(39.952))])
positions=old[cols].to_numpy()
eligible=[]
with ZipFile(archive) as z:
    audit=[]
    newbank=[]
    for m in sorted(z.infolist(),key=lambda f:f.filename):
        blob=z.read(m)
        with Image.open(io.BytesIO(blob)) as image:
            ex=image.getexif();gps=ex.get_ifd(34853)
            lat,lon=coordinate(gps,1,"NS"),coordinate(gps,3,"EW")
            rgb=rgb224(image); it=entry(m.filename,rgb)
            point=np.array([lat,lon])
            dist=np.linalg.norm((positions-point)*scale,axis=1)
            held=dist[old.split!="train"].min()
            oldname,oldkind=match(it,labeled)
            rawname,rawkind=match(it,unlabeled)
            newname,newkind=match(it,newbank)
            decision="train"
            if dist.min()>100:decision="outside_footprint"
            elif held<=6:decision="holdout_buffer"
            elif oldkind:decision="matches_existing_labeled"
            elif newkind:decision="redundant_in_batch"
            audit.append(dict(original=m.filename,Latitude=lat,Longitude=lon,
                sha256=hashlib.sha256(blob).hexdigest(),pixel_sha256=it[1],duplicate_in_batch=newname,
                duplicate_kind=newkind,match_old_labeled=oldname,old_labeled_match_kind=oldkind,
                match_old_unlabeled=rawname,old_unlabeled_match_kind=rawkind,nearest_old_m=dist.min(),
                nearest_holdout_m=held,taken=ex.get_ifd(34665).get(36867),gps_date=str(gps.get(29)),
                gps_time=str(gps.get(7)),decision=decision))
            if not newkind:newbank.append(it)
            if decision!="train":continue
            filename="experiment/new_photos/"+it[1][:20]+".png"
            Image.fromarray(np.asarray(rgb)).save(version/filename,compress_level=1)
            eligible.append(dict(file_name=filename,Latitude=lat,Longitude=lon,source=archive.stem,
                original=m.filename,brightness=np.asarray(rgb.convert("L")).mean(),bearing=np.nan,
                bearing_ref="",taken=ex.get_ifd(34665).get(36867),region="east" if lon>=-75.1912 else "west",split="train",
                group=int(old.iloc[dist.argmin()].group) if dist.min()<=6 else 1000+int(round(lat*1e6))))
df=pd.DataFrame(audit)
df.to_csv(exp/"new_photo_audit.csv",index=False)
final=pd.concat([old,pd.DataFrame(eligible)],ignore_index=True)
assert len(final[final.split=="test"])==76 and len(final[final.split=="val"])==73
final.to_csv(exp/"manifest.csv",index=False)
print("Classification",df.decision.value_counts().to_dict(),"total",len(df),flush=True)
for field in ["duplicate_kind","old_labeled_match_kind","old_unlabeled_match_kind"]:print(field,df[field].value_counts().to_dict())
print("Unique SHA",df.sha256.nunique(),"pixels",df.pixel_sha256.nunique(),flush=True)
print("Training rows",len(final[final.split=="train"]),flush=True)
