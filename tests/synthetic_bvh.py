"""Tiny synthetic 100STYLE-layout BVH writer (23 joints, mirror-symmetric rig) for the CPU tests in this folder."""
import numpy as np, sys
from pathlib import Path
NAMES = ["Hips","Chest","Chest2","Chest3","Chest4","Neck","Head",
 "RightCollar","RightShoulder","RightElbow","RightWrist","LeftCollar","LeftShoulder","LeftElbow","LeftWrist",
 "RightHip","RightKnee","RightAnkle","RightToe","LeftHip","LeftKnee","LeftAnkle","LeftToe"]
PAR = [-1,0,1,2,3,4,5, 4,7,8,9, 4,11,12,13, 0,15,16,17, 0,19,20,21]
def off(n):
    s = -1.0 if n.startswith("Right") else 1.0   # Right side at -x, Left at +x: an exact mirror pair
    t = {"Hips":(0,100,0),"Chest":(0,10,0),"Chest2":(0,10,0),"Chest3":(0,10,0),"Chest4":(0,10,0),"Neck":(0,15,0),"Head":(0,10,0)}
    if n in t: return t[n]
    if "Collar" in n: return (s*5,10,0)
    if "Shoulder" in n: return (s*12,0,0)
    if "Elbow" in n: return (s*28,0,0)
    if "Wrist" in n: return (s*25,0,0)
    if "Hip" in n: return (s*9,-5,0)
    if "Knee" in n: return (0,-42,0)
    if "Ankle" in n: return (0,-42,0)
    if "Toe" in n: return (0,-5,12)
def write(path, frames=600, seed=0, ft=1/60):
    rng = np.random.default_rng(seed)
    lines=["HIERARCHY"]
    def emit(i, ind):
        o = off(NAMES[i]); ch = "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" if i==0 else "3 Zrotation Xrotation Yrotation"
        lines.append("  "*ind + ("ROOT " if i==0 else "JOINT ")+NAMES[i]); lines.append("  "*ind+"{")
        lines.append("  "*(ind+1)+f"OFFSET {o[0]:.4f} {o[1]:.4f} {o[2]:.4f}"); lines.append("  "*(ind+1)+"CHANNELS "+ch)
        kids=[k for k in range(len(NAMES)) if PAR[k]==i]
        for k in kids: emit(k, ind+1)
        if not kids:
            lines.append("  "*(ind+1)+"End Site"); lines.append("  "*(ind+1)+"{"); lines.append("  "*(ind+2)+"OFFSET 0 0 5"); lines.append("  "*(ind+1)+"}")
        lines.append("  "*ind+"}")
    emit(0,0)
    lines += ["MOTION", f"Frames: {frames}", f"Frame Time: {ft:.6f}"]
    t = np.arange(frames)*ft
    for f in range(frames):
        row=[0.0, 100+1.5*np.sin(2*np.pi*1.8*t[f]*2), 120*t[f]*0.1+0.0, 0,0,0]
        row[0]=2*np.sin(2*np.pi*0.3*t[f])
        for i in range(1,len(NAMES)):
            ph = 2*np.pi*1.0*t[f] + (np.pi if NAMES[i].startswith("Right") else 0)
            n=NAMES[i]; z=x=y=0.0
            if "Hip" in n: x=25*np.sin(ph)
            elif "Knee" in n: x=max(0,30*np.sin(ph+1.0))
            elif "Shoulder" in n: x=20*np.sin(ph+np.pi); y=5*np.sin(ph)
            elif "Elbow" in n: x=10+8*np.sin(ph)
            else: x=2*np.sin(0.5*ph)
            row += [z+rng.normal(0,.2), x, y+rng.normal(0,.2)]
        lines.append(" ".join(f"{v:.5f}" for v in row))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines)+"\n", encoding="utf-8")
