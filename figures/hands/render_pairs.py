"""Render six hand–object pairs from the pinned v7 checkout at nominal reset, in metres."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import render_hands as studio

OBJECTS = dict(revo3="077_rubiks_cube", leap="013_apple", allegro="014_lemon",
               wuji="053_mini_soccer_ball", shadow="062_dice", sharpa="054_softball")

def load(root, name):
    return json.loads((root/(name+".json")).read_text())

def place(root, hand, obj, layout, cfg):
    from object_sizing import size_for
    name = obj['name']
    path = root / obj['usd']
    stage = Usd.Stage.Open(str(path))
    mesh = next(UsdGeom.Mesh(prim) for prim in stage.Traverse()
                if prim.GetName() == "VisualMesh")
    verts = np.asarray(mesh.GetPointsAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    uv = np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").ComputeFlattened()).reshape(-1,2)
    assert len(uv) == 3*len(faces)
    pose = load(root, 'initial_poses')[name]
    extent = load(root,'object_sizes')[name]
    quat = Rotation.from_quat(pose[3:])
    dims, gain = size_for(hand,obj,extent,pose[3:])
    tilt = Rotation.from_euler('xy',cfg['PALM_TILT_DEG'][hand],degrees=True)
    xyz = np.array(pose[:3])
    if hand!='revo3':
        xyz += layout[hand]['offset']
        xyz += load(root,'six_hand/offsets').get(hand,{}).get(name,[0,0,0])
    xyz[2] += .5*(np.abs(quat.as_matrix())@dims)[2]*(gain-1)
    xyz += load(root,'six_hand/sizing_offsets').get(hand,{}).get(name,[0,0,0])
    xyz += load(root,'six_hand/pocket_offsets').get(hand,{}).get(name,[.015,0,.006])
    # Pivot translation cancels when measuring from the co-rotated hand root.
    xyz -= [0.,0.,.5]
    v = tilt.apply(quat.apply(verts*extent/.045*gain) + xyz)
    return (v,faces,dict(texture=path.with_name('texture_map.png'),uv=uv)), gain

def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--width',type=int,default=960);ap.add_argument('--samples',type=int,default=32)
    args=ap.parse_args();root=args.source.resolve();out=args.output;out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/'six_hand'))
    studio.mi.set_variant('llvm_ad_rgb');studio.dr.set_thread_count(12)
    cfg=studio.literal_config(root/'six_hand/config.py');layout=load(root,'six_hand/layout')
    objects={o['name']:o for o in load(root,'configs/ycb49_manifest')};records={}
    for hand,name in OBJECTS.items():
        parts,r,u,l,record=studio.usd_scene(root,hand,cfg,layout)
        obj,gain=place(root, hand,objects[name],layout,cfg)
        gap=cKDTree(np.concatenate([v for v,_,_ in parts])).query(obj[0])[0].min()
        print(hand,name,'nearest sampled surface vertices, mm',round(1000*gap,2),flush=True)
        studio.draw_hand(parts+[obj],r,u,l,args.width,args.samples).save(out/(hand+'.png'))
        records[hand]=dict(record,object=name,nominal_size_gain=gain,nearest_surface_vertices_mm=1000*gap)
    (out/'provenance.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    main()
