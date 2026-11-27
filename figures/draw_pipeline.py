"""Render the six_hand v7 method as editable SVG, a vector PDF, and a PNG.

Run beside morphologies.jpg using Python with Pillow and NumPy, plus Inkscape.
Source revision d7fd836a0eb6770aa2aa11e0256a33b165d6158e:
six_hand/{config,env,models,roles,train}.py. The six hand thumbnails are studio renders
of the native visual meshes at the nominal v7 joint targets; see
../asset-review/hands/render_hands.py. Surface points and histories are schematics.
"""
import base64
from io import BytesIO
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
W, H = 1000, 393
INK, MUTED = "#182d3a", "#435968"
TEAL, BLUE, ORANGE = "#087765", "#275f87", "#ad501e"
PALE, GRID, TRAIN = "#e3f3ef", "#c9d7de", "#f1eef8"
VIOLET = "#654b80"
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
         f'width="7.16in" height="{7.16*H/W:.4f}in" viewBox="0 0 {W} {H}">',
         '<title>Shared in-hand orientation policy and grouped PPO training</title>']


def rect(x,y,w,h,fill="none",stroke="none",r=0,sw=1):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def label(x,y,txt,size=15,color=INK,bold=False,anchor="start",italic=False):
    parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Liberation Sans,Arial" '
                 f'font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}" '
                 f'font-size="{size}" text-anchor="{anchor}">{escape(txt)}</text>')


def line(x1,y1,x2,y2,colour=GRID,sw=1,dash=""):
    parts.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{colour}" stroke-width="{sw}" '
                 f'stroke-dasharray="{dash or "none"}" fill="none" stroke-linecap="round"/>')


def path(d,colour=INK,sw=1.4,fill="none"):
    parts.append(f'<path d="{d}" fill="{fill}" stroke="{colour}" stroke-width="{sw}" '
                 'stroke-linecap="round" stroke-linejoin="round"/>')


def arrow(x1,y1,x2,y2,colour=INK,sw=1.5,head=5.5):
    vec=np.array([x2-x1,y2-y1],dtype=float)
    unit=vec/np.linalg.norm(vec)
    end=np.array([x2,y2]); a=end-head*unit; tangent=np.array([-unit[1],unit[0]])*head*.46
    line(x1,y1,*a,colour,sw)
    left,right=a+tangent,a-tangent
    path(f'M {end[0]},{end[1]} L {left[0]},{left[1]} L {right[0]},{right[1]} Z',colour,0,colour)


def dot(x,y,r,fill,stroke="none"):
    parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}"/>')


def title(x,letter,txt):
    label(x,25,letter,18,TEAL,True)
    label(x+28,25,txt,20,INK,True)


def thumb(img,x,y,w=78,h=50):
    stream=BytesIO(); img.save(stream,format="JPEG",quality=91)
    raw=base64.b64encode(stream.getvalue()).decode()
    parts.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" '
                 f'preserveAspectRatio="none" xlink:href="data:image/jpeg;base64,{raw}"/>')


rect(0,0,W,H,"white")
title(6,"a","Simulation & commands")
title(298,"b","761-D palm-frame input")
title(651,"c","One shared actor")
line(6,37,268,37,TEAL,2.2); line(298,37,617,37,TEAL,2.2); line(651,37,991,37,TEAL,2.2)
arrow(273,37,289,37,TEAL,2); arrow(622,37,642,37,TEAL,2)

# Native hand models from the same view; illustrative robot frames only.
montage=Image.open(OUT/'morphologies.jpg')
hands=['Revo3','LEAP','Allegro','Wuji','Shadow','Sharpa']
label(6,61,"Six fixed-wrist hands",15,INK,True)
for i,hand in enumerate(hands):
    c,r=i%3,i//3; x,y=6+c*88,70+r*70
    image=montage.crop((c*216,r*138,(c+1)*216,(r+1)*138))
    thumb(image,x,y); label(x+39,y+64,hand,13.4,MUTED,False,"middle")
label(6,226,"30 objects in the main protocol",15,INK,True)
label(6,249,"At reset, sample one of four modes",14,MUTED)
for i,(txt,w) in enumerate([('±X',44),('±Y',44),('±Z',44),('Random 3D',102)]):
    x=6+[0,50,100,150][i]; rect(x,258,w,23,PALE,"none",3);label(x+w/2,274,txt,14,TEAL,True,"middle")
label(6,302,"Axis goals advance in 22.5° steps.",13.7,MUTED)

# Surface-field schematic. A projection of 64 points on a unit sphere; the
# teal vectors are tangent to an orbit around the illustrated desired axis.
label(298,61,"Surface geometry",15,INK,True)
center=np.array([350.,111.]);radius=35.; n=64;golden=np.pi*(3-np.sqrt(5))
spin=np.array([0.05,0.58,0.81]);spin/=np.linalg.norm(spin)
P=[]
for j in range(n):
    z=1-2*(j+.5)/n; phi=j*golden;rad=np.sqrt(1-z*z)
    xyz=np.array([rad*np.cos(phi),rad*np.sin(phi),z]); P.append(xyz)
def project(q):return np.array([q[0],-q[1]])
for i in np.argsort(np.array(P)[:,2]):
    p=P[i];q=center+radius*project(p)
    central=p[0]<-.45 and p[1]<.38 and p[2]>.15
    dot(*q,1.65+(p[2]+1)*.45,ORANGE if central else (BLUE if p[2]>0 else "#9dbacb"))
    if i in (15,17,24,30,33,38,43):
        v=project(np.cross(spin,p));arrow(*q,*(q+v*15),TEAL,1.6,4.7)
axisv=project(spin);arrow(*(center+radius*.4*axisv),*(center+radius*1.8*axisv),TEAL,1.8)
label(406,85,"64 mesh points × 10 features",15,INK,True)
label(406,106,"Coordinates, tip proximity,",14,MUTED)
label(406,124,"desired tangent field",14,MUTED)
label(406,147,"PointNet · max + mean pooling",13.5,TEAL,True)
line(298,162,618,162)
label(298,185,"Motion history",15,INK,True)
# Frames ordered oldest to newest, with one simple waveform from each.
for j in range(4):
    x=301+j*18; yy=197+(3-j)*1.8
    rect(x,yy,24,25,"#fff","#92afba",2)
    path(f'M{x+2},{yy+17} l5,-4 4,2 4,-8 5,4',BLUE,1.6)
label(406,205,"4 frames + differences",15,INK,True)
label(406,226,"Joint, action and object history",13.6,MUTED)
line(298,239,618,239)
label(298,261,"Task and hand state",15,INK,True)
label(298,282,"6D rotations · goal axis · joint / finger masks",13.8,MUTED)
label(298,302,"Hand identity + physical descriptors",13.8,MUTED)

label(651,61,"Hand-conditioned digit tokens (FiLM)",15,INK,True)
token_colors=["#4588a2"]+["#75aa9c"]*5
for i,(txt,col) in enumerate(zip(["Global","T","I","M","R","L"],token_colors)):
    x=655+[0,65,97,129,161,193][i];w=54 if i==0 else 25
    rect(x,71,w,24,"#e3eef4" if i==0 else PALE,col,4)
    label(x+w/2,88,txt,13.5,INK,True,"middle")
label(888,87,"masked slots",13,MUTED)
rect(652,105,338,35,PALE,"#87b7a9",4)
label(821,127,"2 attention blocks · 4 heads · 128-D tokens",14.4,TEAL,True,"middle")
arrow(819,96,819,104,TEAL,1.5,4)
label(651,164,"Two action paths",15,INK,True)
rect(651,174,157,37,"#e6eff6","none",4)
rect(833,174,157,37,"#faecdf","none",4)
label(729,197,"Functional roles",15,BLUE,True,"middle")
label(911,197,"Digit residuals",15,ORANGE,True,"middle")
path("M 729,211 L 729,224 L 814,224",BLUE,1.4)
path("M 911,211 L 911,224 L 826,224",ORANGE,1.4)
dot(820,224,7,"white","#91a4ad");label(820,228.6,"+",15,INK,True,"middle")
arrow(820,231,820,241,INK,1.4,4)
rect(651,243,339,31,"#edf1f2","none",4)
label(820.5,263,"Cradle anchor + bounded, masked output",14.1,INK,True,"middle")
label(651,300,"25 slots → native joint / tendon targets",14.5,MUTED)

# The critic consumes its own encoding of observations; this strip is
# intentionally separate from the actor's control path above.
rect(4,319,989,66,"#f4f1f7","#e1dbe8",5)
label(16,343,"TRAINING ONLY",12.3,VIOLET,True)
label(16,367,"Rollouts",19,VIOLET,True)
line(135,330,135,375,"#d7cfdf",1)
label(151,345,"Independent critic",15,INK,True)
label(151,366,"Same encoder design",13.7,MUTED)
arrow(307,352,333,352,VIOLET,1.5)
# A 6 x 4 diagram, illustrating value heads indexed by hand and mode.
for r in range(4):
    for c in range(6):
        rect(344+c*7.6,335+r*8,6,6,["#a0b8c5","#97b9b7","#b6a7c9","#d9b898"][r],"none",.8)
label(400,345,"24 value heads",15,INK,True)
label(400,366,"6 hands × 4 modes",13.7,MUTED)
arrow(538,352,563,352,VIOLET,1.5)
label(576,345,"Group-wise advantage normalization",15,INK,True)
label(576,366,"Moments aggregated across training ranks",13.7,MUTED)
arrow(859,352,882,352,VIOLET,1.5)
label(891,345,"PPO",15,VIOLET,True)
label(891,366,"update",14,MUTED)

parts.append('</svg>')
svg=OUT/'pipeline.svg';svg.write_text('\n'.join(parts))
for extension in ('pdf','png'):
    command=['inkscape',str(svg),'--export-area-page',f'--export-filename={OUT / ("pipeline."+extension)}']
    if extension=='pdf':command.append('--export-text-to-path')
    else:command.append('--export-width=2200')
    subprocess.run(command,check=True)
