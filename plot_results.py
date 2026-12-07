"""Visualize held-out error and the highest-error images without altering any source image."""
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_gps import ROOT

def main():
    df=pd.read_csv(ROOT/"test_predictions.csv")
    train=pd.read_csv(ROOT/"manifest.csv").query("split=='train'")
    project=lambda lat,lon: ((lon+75.194)*85350,(lat-39.95)*111195)
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout="constrained")
    x,y=project(df.Latitude,df.Longitude)
    xt,yt=project(train.Latitude,train.Longitude)
    limit=max(df.baseline_m.max(),df.winner_m.max())
    for ax,name,title in zip(axes,["baseline","winner"],["Course baseline","Selected model"]):
        ax.scatter(xt,yt,color="#ccd3d9",s=12,label="Training location")
        points=ax.scatter(x,y,c=df[name+"_m"],cmap="viridis",vmin=0,vmax=limit,s=28,edgecolors="#222222",linewidths=.2)
        ax.axvline((-75.1912+75.194)*85350,color="#899399",ls="--",lw=.9)
        ax.set(aspect="equal",xlabel="East (m)",ylabel="North (m)",title=title)
        ax.legend(frameon=False,fontsize=8,loc="lower right")
    fig.colorbar(points,ax=axes,label="Held-out photo error (m)",shrink=.85)
    fig.savefig(ROOT/"spatial_error.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9.3,3.3),layout="constrained")
    for ax,(_,row) in zip(axes,df.nlargest(3,"winner_m").iterrows()):
        with Image.open(row.file_name) as image:
            ax.imshow(image)
        ax.axis("off")
        ax.set_title(f"{row.original.split('/')[-1]}\n{row.winner_m:.1f} m  |  bearing {row.bearing:.0f}°",fontsize=10)
    fig.savefig(ROOT/"hard_cases.jpg",dpi=120)
    plt.close(fig)

if __name__=="__main__":
    main()
