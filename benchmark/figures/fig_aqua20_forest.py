import csv, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
rows=[r for r in csv.DictReader(open(src)) if r["protocol"]=="P0_primary"]
assert len(rows)==30, len(rows)
B=[("resnet18","ResNet-18"),("resnet50","ResNet-50"),("convnext","ConvNeXt-S"),("eva02","EVA-02-B"),("lp","DINOv3-LP"),("lora","DINOv3-LoRA")]
V=[("clahe","CLAHE"),("mlle","MLLE"),("semiuir","Semi-UIR"),("ssuie","SS-UIE"),("cclnet","CCL-Net")]
d={(r["backbone"],r["version"]):r for r in rows}
keys={r["backbone"] for r in rows}; bmap={}
for k,_ in B:
    m=[x for x in keys if x.startswith(k) or k in x]; assert len(m)==1,(k,m); bmap[k]=m[0]
INK,MUTED,BLUE,GRID="#191919","#666666","#257de0","#e5e5e5"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5})
fig,axs=plt.subplots(2,3,figsize=(7.2,4.4),sharex=True,sharey=True)
for ax,(k,name) in zip(axs.flat,B):
    for i,(v,_) in enumerate(V):
        r=d[(bmap[k],v)]; y=len(V)-1-i
        e,lo,hi=(float(r[c])*100 for c in ("delta_mF1","ci95_lo","ci95_hi"))
        sig=float(r["p_holm_within_protocol"])<0.05
        ax.plot([lo,hi],[y,y],color=BLUE,lw=2,solid_capstyle="round",zorder=2)
        ax.scatter([e],[y],s=42,zorder=3,facecolor=BLUE if sig else "white",edgecolor=BLUE,linewidth=2)
    ax.axvline(0,color=MUTED,lw=1,zorder=1)
    ax.set_title(name,fontsize=9,color=INK,loc="left")
    ax.grid(axis="x",color=GRID,lw=0.8); ax.set_axisbelow(True)
    for s in ("top","right","left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED,length=0)
axs[0,0].set_yticks(range(len(V))); axs[0,0].set_yticklabels([n for _,n in V][::-1])
for ax in axs.flat: ax.tick_params(axis="y",labelcolor=INK)
for ax in axs[1]: ax.set_xlabel("Δ macro-F1 vs raw (points)",color=INK)
from matplotlib.lines import Line2D
h=[Line2D([],[],marker="o",ls="-",color=BLUE,mfc=BLUE,lw=2,ms=6,label="Holm-significant (primary family, 30 tests)"),
   Line2D([],[],marker="o",ls="-",color=BLUE,mfc="white",mew=2,lw=2,ms=6,label="Not significant")]
fig.legend(handles=h,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.06,1,1))
fig.savefig(out+".png",dpi=300); fig.savefig(out+".pdf")
