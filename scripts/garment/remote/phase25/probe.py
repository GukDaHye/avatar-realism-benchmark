import sys,numpy as np,json
sys.path.insert(0,'scripts/garment/remote/phase25')
import p25
from collections import Counter
mz=np.load("/home/higgs/garment-bench/shared_inputs/mannequin/mannequin_presets.npz");nm=mz["joint_names"]
mo=np.load("outputs/phase25/work/body_motion_24f.npz")
for g in sys.argv[1:]:
    z=np.load(f"outputs/phase25/work/{g}/prepared.npz");X=np.load(f"outputs/phase25/work/{g}/warp_sim.npy").astype(float)
    e,_=p25.edges(z["sf"]);sv=z["sv"];l0=np.linalg.norm(sv[e[:,0]]-sv[e[:,1]],axis=1)
    for k in (0,5,6,15,20):
        s=np.linalg.norm(X[k][e[:,0]]-X[k][e[:,1]],axis=1)/l0-1
        b=s>0.25; m=sv[e].mean(1)[b]; pin=z["s_anchor"][e].any(1)[b]; an=np.abs((sv[e[:,0]]-sv[e[:,1]])/l0[:,None])[b]
        h=np.histogram2d(np.abs(m[:,0]),m[:,2],bins=[[0,.1,.15,.2,.25,.35,.6],[.2,.5,.8,.95,1.1,1.2,1.25,1.3,1.36,1.45]])[0].astype(int)
        print(g,k,"n>25%",b.sum(),"pinned",pin.sum(),"dir",an.mean(0).round(2) if b.any() else "");print(h) if b.sum()>60 else 0
