"""Aakriti defense figures. Run from project root with Python 3.11, pandas and matplotlib."""
from pathlib import Path
import argparse, csv, hashlib, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter, MaxNLocator

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path.cwd())
parser.add_argument("--out", type=Path, default=Path("defense/evidence/research_charts"))
args = parser.parse_args()
root = args.root.resolve()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
run = root / "runs"
SIFT, LEARN, HYBRID, REJECT = "#386aa3", "#16958b", "#8660a9", "#b85a52"
colors = [SIFT, LEARN, HYBRID]
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.facecolor": "white",
                     "axes.axisbelow": True, "savefig.facecolor": "white"})
manifest = []

def path(name, file="summary.json"):
    p = run / name / file
    if not p.is_file(): raise FileNotFoundError(p)
    return p

def js(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def table(p): return pd.read_csv(p)
def hashfile(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def figure(title, n=2, subtitle="Buddha-S01 | Single-object experiment"):
    f, axs = plt.subplots(1, n, figsize=(5.2*n, 5.0), squeeze=False)
    f.suptitle(title, fontsize=17, fontweight="bold", y=.97)
    f.text(.5,.895,subtitle, ha="center", fontsize=10, color="#49576c")
    return f, axs.ravel()

def bars(ax, labels, values, title, unit, cs=None, fmt=",.0f", limit=None):
    b = ax.bar(labels, values, color=(cs if cs is not None else colors[:len(labels)]), width=.63)
    ax.set_title(title, pad=12); ax.set_ylabel(unit)
    ax.grid(axis="y", alpha=.2)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.3g}"))
    if fmt == ",.0f":
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.bar_label(b, labels=[format(v,fmt) for v in values], padding=4, fontsize=10)
    ax.set_ylim(0, limit if limit is not None else max(values)*1.22 or 1)
    return b

def save(f, name, sources, note):
    f.tight_layout(rect=(0,.09,1,.85))
    f.text(.5,.035,note,ha="center",va="center",fontsize=9,color="#49576c",wrap=True)
    png=out/(name+".png")
    f.savefig(png, dpi=300)
    plt.close(f)
    manifest.append({"figure":png.name,"sha256":hashfile(png),"sources":[{"path":str(p.relative_to(root)).replace("\\","/"),"sha256":hashfile(p)} for p in sources],"caption_note":note})
    print("PASS:",png.name)

s=path("sift-features-20261218-170559-065929")
l=path("superpoint-features-20261218-173738-896445")
m=path("matching-full-20261218-181657-630627")
g=path("geometry-full-20261218-190218-811376")
p=path("pair-quality-full-20261218-195809-989940","paired_features.csv")
sel=path("selector-full-20261218-210013-306417")
dec=sel.parent/"decisions.csv"
graph=sel.parent/"graph_metrics.csv"
sp=path("sparse-quality-comparison-20261219-102717-472990","comparison.csv")
mesh=path("mesh-optimization-20261219-164231-398766","comparison.csv")
a=path("mesh-component-repair-20261219-165606-393971","M6A_edge_repair.json")
b=path("mesh-component-repair-20261219-165606-393971","M6B_dominant_component.json")
choice=path("mesh-selection-20261219-170653-030185")
dense=root/"docs"/"LEVEL_15_RUN.md"

S,L=js(s),js(l)
assert S["images_passed"]==L["passed_images"]==96
f,ax=figure("C01 | Feature extraction comparison")
bars(ax[0],["SIFT","SuperPoint"],[S["total_keypoints"],L["total_keypoints"]],"Retained keypoints","Keypoints")
bars(ax[1],["SIFT","SuperPoint"],[S["median_grid_coverage"]*100,L["median_grid_coverage"]*100],"Median grid coverage","Percent",fmt=".1f",limit=120)
save(f,"C01_L04_L05_features",[s,l],"96 images per branch; feature count and spatial coverage are not geometric accuracy.")

M,G=js(m),js(g)
P=table(p)
assert len(P)==934 and P.pair_id.is_unique
branches=["sift","lightglue"]
labels=["SIFT","Learned"]
geom={r["branch"]:r for r in G["summary"]}
raw=[P[c+"_raw_matches"].sum() for c in branches]
inliers=[P[c+"_unique_inliers"].sum() for c in branches]
assert inliers==[geom[c]["unique_inliers"] for c in branches]
assert [P[c+"_raw_matches"].median() for c in branches]==[M["branches"][c]["median"] for c in branches]
f,ax=figure("C02 | Matching and geometric verification")
bars(ax[0],labels,raw,"Raw correspondences","Total")
bars(ax[1],labels,inliers,"Unique geometric inliers","Total")
save(f,"C02_L06_L07_matching",[m,g,p],"Same 934 pairs; USAC_MAGSAC, 2 px threshold. Inliers precede Level 9 eligibility filtering.")

f,ax=figure("C03 | Pair-quality feature distributions")
for j,(col,title) in enumerate([("unique_inlier_ratio","Unique inlier ratio"),("fg_grid_occupancy_a","Foreground grid occupancy (image A)")]):
    vals=[P[c+"_"+col].dropna().to_numpy()*100 for c in branches]
    bx=ax[j].boxplot(vals,tick_labels=[f"{lab}\n(n={len(v)})" for lab,v in zip(labels,vals)],patch_artist=True,showfliers=False)
    for patch,co in zip(bx["boxes"],colors): patch.set_facecolor(co);patch.set_alpha(.65)
    ax[j].set_title(title);ax[j].set_ylabel("Percent");ax[j].set_ylim(-3,103);ax[j].grid(axis="y",alpha=.2)
save(f,"C03_L08_pair_quality",[p],"Boxes show median and IQR; whiskers 1.5×IQR. Missing values excluded; outlier markers hidden.")

D=table(dec); T=js(sel)
assert len(D)==T["candidate_pairs"]==934 and D.pair_id.is_unique
strategies=["SIFT","LEARNED","REJECT"]
counts=D.strategy.value_counts().reindex(strategies).to_numpy()
assert list(counts)==[T["strategy_counts"][c] for c in strategies]
f,ax=figure("C04 | Confidence-guided selector decisions",2)
bars(ax[0],["SIFT","Learned","Reject"],counts,"All candidate pairs","Pairs",[SIFT,LEARN,REJECT])
rings=["bottom-bottom","bottom-mid","bottom-top","mid-mid","mid-top","top-top"]
ct=pd.crosstab(D.ring_pair,D.strategy).reindex(index=rings,columns=strategies,fill_value=0)
base=np.zeros(len(ct))
for c,co in zip(strategies,[SIFT,LEARN,REJECT]):
    ax[1].barh(ct.index,ct[c],left=base,color=co,label=c.title());base+=ct[c].to_numpy()
ax[1].invert_yaxis();ax[1].set_title("By ring pair");ax[1].set_xlabel("Pairs");ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,fontsize=9,frameon=False)
save(f,"C04_L09_selector",[sel,dec],"29 SIFT selections are replacements within the learned-eligible graph, not additional edges.")

B=table(graph).set_index("graph").loc[["sift_baseline","learned_baseline","hybrid"]]
labels3=["SIFT","Learned","Hybrid"]
f,ax=figure("C05 | Accepted image-pair graph connectivity",3)
for j,(col,title) in enumerate([("edges","Accepted edges"),("largest_component","Largest component"),("components","Connected components")]):
    bars(ax[j],labels3,B[col].tolist(),title,"Images" if j==1 else "Count",limit=110 if j==1 else None)
save(f,"C05_L09_graph",[sel,graph],"Learned and hybrid have identical accepted edge sets. Graph connectivity does not guarantee camera registration.")

Q=table(sp).set_index("branch").loc[["sift","learned","hybrid"]]
f,ax=figure("C06 | Sparse SfM reconstruction comparison",3)
bars(ax[0],labels3,Q.registered_images.tolist(),"Registered images","Images",limit=110)
bars(ax[1],labels3,Q.sparse_points.tolist(),"Sparse point count","Points")
bars(ax[2],labels3,Q.common_image_mean_error_px.tolist(),"Common-view mean error","Pixels",fmt=".3f")
save(f,"C06_L11_L12_sparse",[sp],"Error measured on 20 common registered images; observation sets can differ. Sparse point count is not surface accuracy.")

doc=dense.read_text(encoding="utf-8-sig")
vals=[]
for label in ["Raw dense cloud","SOR candidate","Radius candidate","Spatially cleaned SOR"]:
    found=re.search(r"\|\s*"+re.escape(label)+r"\s*\|\s*(\d+)\s*\|",doc)
    if not found: raise ValueError("Missing Level 15 metric: "+label)
    vals.append(int(found.group(1)))
raw_count,sor,radius,clean=vals
f,ax=figure("C07 | Dense point-cloud cleaning")
bars(ax[0],["Raw","SOR","Radius","Cleaned"],vals,"Point count","Points",[SIFT,LEARN,"#a7aeb9",HYBRID])
bars(ax[1],["SOR","Radius","Cleaned"],[raw_count-sor,raw_count-radius,raw_count-clean],"Points removed vs raw","Points",[LEARN,"#a7aeb9",HYBRID])
save(f,"C07_L15_dense_cleaning",[dense],f"Cleaned SOR is the primary result: {100*clean/raw_count:.4f}% retained. Radius filtering was an alternative, not a sequential stage.")

V=table(mesh); names=[x.split("_")[0] for x in V.candidate]
mvc=["#657488","#92aaba","#92aaba","#92aaba",HYBRID]
f,ax=figure("C08 | Mesh optimization trade-offs",2)
ax[0].scatter(V.area_retention_percent,V.unsupported_percent,c=mvc,s=85)
for x,y,n in zip(V.area_retention_percent,V.unsupported_percent,names):
    offs={"M0":(-18,8),"M1":(8,6),"M2":(-18,14),"M3":(-6,12),"M4":(12,-16)}[n]
    ax[0].annotate(n,(x,y),xytext=offs,textcoords="offset points",fontsize=11)
ax[0].set_yscale("log");ax[0].set_ylim(.001,30);ax[0].set_xlim(81,103)
ax[0].set_xlabel("Total area retained (%)");ax[0].set_ylabel("Estimated unsupported surface (%)")
ax[0].set_title("Support vs total area");ax[0].grid(alpha=.2)
bars(ax[1],names,V.coverage_percent.tolist(),"Cloud coverage","Percent",mvc,fmt=".2f",limit=117)
save(f,"C08_L16_mesh_tradeoffs",[mesh],"M1–M4 failed the original constraints. Log scale on unsupported surface; coverage is threshold-based.")

A,B=js(a),js(b)
C=js(choice)
assert C["selected_candidate"]==A["candidate"] and C["demonstration_candidate"]==B["candidate"]
base=V.iloc[0]
labels_mesh=["M0","M6A","M6B"]
mesh_colors=["#657488",HYBRID,LEARN]
f,ax=figure("C09 | Mesh topology before and after repair",3)
for j,(key,title) in enumerate([("non_manifold_edges","Non-manifold edges"),("boundary_edges","Boundary edges"),("components","Connected components")]):
    bars(ax[j],labels_mesh,[base[key],A["topology"][key],B["topology"][key]],title,"Count",mesh_colors)
save(f,"C09_L16_mesh_topology",[mesh,a,b,choice],"M6A and M6B remain non-watertight, non-orientable and non-vertex-manifold. Self-intersection not evaluated.")

f,ax=figure("C10 | Final mesh support and geometry retention",3)
bars(ax[0],labels_mesh,[base.unsupported_percent,A["geometry"]["unsupported_surface_percent"],B["geometry"]["unsupported_surface_percent"]],"Unsupported surface","Percent",mesh_colors,fmt=".3f")
bars(ax[1],labels_mesh,[100,A["estimated_supported_area_retention_from_raw_percent"],B["estimated_supported_area_retention_from_raw_percent"]],"Estimated supported area retained","Percent of M0 supported area",mesh_colors,fmt=".2f",limit=120)
bars(ax[2],labels_mesh,[base.cloud_rmse,A["geometry"]["cloud_to_mesh"]["rmse"],B["geometry"]["cloud_to_mesh"]["rmse"]],"Cloud-to-mesh RMSE","Normalized units",mesh_colors,fmt=".6f")
save(f,"C10_L16_final_mesh_support",[mesh,a,b,choice],"M6A primary; M6B demonstration. Supported area is not total area; original area constraint failed (documented exception). No ground truth.")
(out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print(f"COMPLETE: {len(manifest)} figures; source and image SHA-256 hashes recorded.")
