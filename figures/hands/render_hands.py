"""Render the v7 fixed-wrist hand assets at their nominal joint targets with Mitsuba 3.

Run against an unpacked d7fd836 branch with OpenUSD, numpy, Pillow, scipy and
mitsuba 3.9.1 in the same Python environment. No simulation or policy is run.
"""
import argparse
import ast
import hashlib
import json
import subprocess
from xml.sax.saxutils import escape
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation


HAND_NAMES = {"revo3": "Revo3", "leap": "LEAP", "allegro": "Allegro", "wuji": "Wuji", "shadow": "Shadow", "sharpa": "Sharpa"}
BASE_SLOTS = {"revo3": (5, 15), "leap": (6, 16), "allegro": (5, 15), "wuji": (6, 16), "shadow": (5, 15), "sharpa": (6, 16)}
HERE = Path(__file__).resolve().parent


def literal_config(file):
    """Read published calibration constants without importing the simulation stack."""
    tree = ast.parse(file.read_text())
    return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"CAGED_JOINTS", "PALM_TILT_DEG"}}


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def transform(pos, quat=None):
    m = np.eye(4)
    m[:3, 3] = np.asarray(pos)
    if quat is not None:
        m[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    return m


def pose_links(prims, cache, angles):
    joints = [UsdPhysics.Joint(p) for p in prims if p.IsA(UsdPhysics.Joint)]
    by_name = {j.GetPrim().GetName(): j for j in joints}
    assert not set(angles).difference(by_name), "Configured actuators absent from USD"
    child_map = {}
    for joint in joints:
        p, c = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if p and c:
            child_map[c[0]] = (p[0], joint)
    memo = {}

    def pose(prim):
        path = prim.GetPath()
        if path in memo:
            return memo[path]
        if path not in child_map:
            result = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        else:
            parent, joint = child_map[path]
            j0 = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            j1 = transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
            motion = np.eye(4)
            angle = angles.get(joint.GetPrim().GetName(), 0.0)
            if angle:
                axis = UsdPhysics.RevoluteJoint(joint.GetPrim()).GetAxisAttr().Get()
                motion[:3, :3] = Rotation.from_euler(str(axis or "X").lower(), angle).as_matrix()
            result = pose(prim.GetStage().GetPrimAtPath(parent)) @ j0 @ motion @ np.linalg.inv(j1)
        memo[path] = result
        return result
    return pose, by_name


def color_parameters(hand, prim, mesh):
    """Studio materials retain the authors' part groups; sRGB values are display choices."""
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    name = mat.GetPrim().GetName().lower() if mat else ""
    c = mesh.GetDisplayColorAttr().Get()
    c = np.array(c[0]) if c else np.array([.55, .55, .55])
    if hand == "leap":
        if c[0] > c[2] + .15:
            return ((.78,.53,.21), .33,.28) if c[1] > .4 else ((.59,.27,.22),.38,.34)
        return ((.66,.70,.72), .43,.3)
    if "silicone" in name:
        return ((.36,.51,.60),.0,.63)
    if "led" in name:
        return ((.13,.66,.66),.08,.24)
    if "polished" in name:
        return ((.77,.82,.85),.76,.17)
    if "aluminum" in name or "silver" in name or name == "metallic":
        return ((.67,.72,.75),.64,.25)
    if "black" in name:
        return ((.20,.225,.24),.23,.40)
    if "green" in name or (hand == "sharpa" and c[1] > c[0]+.1):
        return ((.23,.43,.33),.10,.48)
    if name == "gray" or (hand == "shadow" and not name):
        return ((.40,.44,.46),.35,.36)
    return ((.82,.85,.86),.16,.36)


def linear(rgb):
    a = np.asarray(rgb)
    return np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)


def usd_scene(root, hand, config, layout):
    asset = root / ("assets/revo3_backtrim_v4_physx_baked.usd" if hand == "revo3" else f"assets/six_hand/{hand}/{hand}.usdc")
    st = Usd.Stage.Open(str(asset))
    prims = list(Usd.PrimRange.Stage(st, Usd.TraverseInstanceProxies()))
    cache = UsdGeom.XformCache()
    posed, joints = pose_links(prims, cache, config["CAGED_JOINTS"][hand])
    rest, _ = pose_links(prims, cache, {})
    row = layout[hand]
    q = row.get("root_xyzw", [0,-np.sqrt(.5),0,np.sqrt(.5)])
    tilt = Rotation.from_euler("xy", config["PALM_TILT_DEG"][hand], degrees=True)
    root_rot = (tilt * Rotation.from_quat(q)).as_matrix()
    parts = []
    n_meshes = n_faces = 0
    for prim in prims:
        if not prim.IsA(UsdGeom.Mesh) or "collision" in str(prim.GetPath()).lower():
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputePurpose() in ("guide","proxy") or mesh.ComputeVisibility() == "invisible":
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            raise ValueError(f"Missing rigid body for {prim.GetPath()}")
        # Omit the proximal Shadow forearm outside the wrist-to-fingertip view.
        if hand == "shadow" and body.GetName() == "rh_forearm":
            continue
        mesh_to_body = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()).T
        world = posed(body) @ mesh_to_body
        v = np.asarray(mesh.GetPointsAttr().Get()) @ world[:3,:3].T + world[:3,3]
        v = (v @ root_rot.T) * UsdGeom.GetStageMetersPerUnit(st)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        inds = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if np.all(counts==3):
            faces = inds.reshape(-1,3)
        else:
            starts = np.r_[0, np.cumsum(counts[:-1])]
            faces = np.array([[inds[o],inds[o+i],inds[o+i+1]] for o,n in zip(starts,counts) for i in range(1,n-1)])
        if (mesh.GetOrientationAttr().Get()=="leftHanded") != (np.linalg.det(world[:3,:3])<0):
            faces = faces[:,::-1]
        parts.append((v, faces, color_parameters(hand,prim,mesh)))
        n_meshes += 1
        n_faces += len(faces)
    # True anatomy determines screen-up. The camera sees the opposed thumb and pocket from a three-quarter angle.
    anchors = []
    for slot in BASE_SLOTS[hand]:
        j = joints[row["joints"][slot]]
        parent = st.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0])
        anchors.append((rest(parent) @ np.r_[j.GetLocalPos0Attr().Get(),1])[:3])
    center_tip = next(p for p in prims if p.GetName()==row["tips"][2] and p.HasAPI(UsdPhysics.RigidBodyAPI))
    distal = root_rot @ (rest(center_tip)[:3,3] - np.mean(anchors, axis=0))
    normal = tilt.apply([0.,0.,1.])
    distal = normalize(distal - normal * np.dot(distal,normal))
    across = normalize(np.cross(distal,normal))
    look = normalize(.83*normal - .25*distal - .39*across)
    right = normalize(np.cross(distal,look))
    up = normalize(np.cross(look,right))
    roll = np.deg2rad(83.0)  # Wrist at left, fingertips at right.
    right, up = np.cos(roll)*right + np.sin(roll)*up, -np.sin(roll)*right + np.cos(roll)*up
    return parts, right, up, look, {"asset": str(asset.relative_to(root)), "asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(), "visual_meshes":n_meshes,"triangles":n_faces}


def area(where, target, size, intensity):
    to_world = mi.ScalarTransform4f.look_at(origin=where, target=target, up=[0,0,1]) @ mi.ScalarTransform4f.scale([size,size,1])
    return {"type":"rectangle","to_world":to_world,"emitter":{"type":"area","radiance":{"type":"rgb","value":intensity}}}


def make_mesh(number, v, faces, appearance):
    if isinstance(appearance, dict):
        tex = mi.load_dict({"type":"bitmap","filename":str(appearance["texture"])})
        props = mi.Properties()
        props["bsdf"] = mi.load_dict({"type":"diffuse","reflectance":tex})
        index = faces.ravel()
        dst = mi.Mesh("held_object",len(index),len(faces),props,has_vertex_normals=True,has_vertex_texcoords=True)
        par=mi.traverse(dst)
        par["vertex_positions"]=v[index].astype("float32").ravel()
        normals=np.zeros_like(v)
        areas=np.cross(v[faces[:,1]]-v[faces[:,0]],v[faces[:,2]]-v[faces[:,0]])
        for col in faces.T:
            np.add.at(normals,col,areas)
        par["vertex_normals"]=normalize(normals)[index].astype("float32").ravel()
        uv=appearance["uv"].copy()
        uv[:,1]=1-uv[:,1]
        par["vertex_texcoords"]=uv.astype("float32").ravel()
        par["faces"]=np.arange(len(index),dtype="uint32")
        par.update()
        return dst
    rgb, metallic, roughness = appearance
    props = mi.Properties()
    props["bsdf"] = mi.load_dict({"type":"principled","base_color":{"type":"rgb","value":linear(rgb).tolist()},"roughness":roughness,"metallic":metallic})
    # Numerical welding is for shading normals only; the original triangle positions stay intact.
    # The angle test prevents a chamfer, motor housing or fastener from smoothing into a flat face.
    uv, inv = np.unique(np.round(v,8), axis=0, return_inverse=True)
    f = inv[faces]
    cross = np.cross(uv[f[:,1]]-uv[f[:,0]], uv[f[:,2]]-uv[f[:,0]])
    good = np.linalg.norm(cross,axis=1)>1e-14
    f = f[good]
    normals = normalize(cross[good])
    sums = np.zeros_like(uv)
    np.add.at(sums, f.ravel(), np.repeat(normals,3,axis=0))
    ns = normalize(sums)[f]
    keep_smooth = (ns * normals[:,None,:]).sum(axis=2) > np.cos(np.radians(40))
    ns = np.where(keep_smooth[:,:,None], ns, normals[:,None,:])
    verts = v[faces[good]]
    n = verts.size // 3
    ms = mi.Mesh(f"visual_{number}",n,len(f),props,has_vertex_normals=True)
    par = mi.traverse(ms)
    par["vertex_positions"] = verts.astype('float32').ravel()
    par["vertex_normals"] = ns.astype('float32').ravel()
    par["faces"] = np.arange(n,dtype='uint32')
    par.update()
    return ms


def draw_hand(parts, right, up, look, width, samples):
    coords = np.stack([right,up,look],axis=1)
    projected = [v @ coords for v,_,_ in parts]
    whole = np.concatenate(projected)
    lo, hi = whole.min(0),whole.max(0)
    center = (lo+hi)*.5
    factor = 1.83/max((hi-lo)[:2])
    scene = {"type":"scene","integrator":{"type":"path","max_depth":5,"hide_emitters":True},
             "env":{"type":"constant","radiance":{"type":"rgb","value":[.38,.40,.44]}},
             "sensor":{"type":"orthographic","to_world":mi.ScalarTransform4f.look_at(origin=[0,0,4],target=[0,0,0],up=[0,1,0]),
                       "film":{"type":"hdrfilm","width":width,"height":width,"pixel_format":"rgba","rfilter":{"type":"tent"}}},
             "key":area([-2.8,3.2,4.2],[0,0,0],1.75,[5.3,5.2,5.0]),
             "fill":area([3.0,-.25,3.0],[0,0,0],1.6,[2.1,2.35,2.6]),
             "rim":area([1.4,2.8,-1.2],[0,0,0],1.3,[3.6,3.85,4.0])}
    for i,((v,faces,mat),p) in enumerate(zip(parts,projected)):
        scene[f"part_{i}"] = make_mesh(i,(p-center)*factor,faces,mat)
    img = np.array(mi.render(mi.load_dict(scene),seed=42,spp=samples))
    rgb, alpha = img[:,:,:3],img[:,:,3:]
    # Film is linear and premultiplied. Convert RGB to a straight-alpha sRGB deliverable.
    rgb = rgb/np.maximum(alpha,1e-6)
    rgb = np.clip(rgb,0,None)
    rgb = np.where(rgb>.78, .78 + .22*(1-np.exp(-(rgb-.78)/.22)),rgb)
    rgb = np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
    return Image.fromarray(np.uint8(np.clip(np.concatenate([rgb,alpha],axis=-1),0,1)*255),'RGBA')


def compose(out, layout):
    width,height = 2440,1750
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="11.09in" height="7.955in" viewBox="0 0 {width} {height}">',
           '<rect width="2440" height="1750" fill="#fafaf7"/>']
    def text(x,y,content,size,color,bold=False):
        weight = 'bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" font-family="Liberation Sans,Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(content)}</text>')
    def line(x1,x2,y,color):
        svg.append(f'<path d="M{x1},{y} H{x2}" stroke="{color}" stroke-width="2"/>')
    text(90,139,'Six hands for in-hand manipulation',82,'#182a34',True)
    text(94,199,'Simulated right hands in their calibrated starting postures',37,'#4e626a')
    left,top,cw,ch = 90,247,753,678
    thumbs=Image.new('RGB',(648,276),'white')
    for n,(hand,name) in enumerate(HAND_NAMES.items()):
        x,y=left+n%3*cw,top+n//3*ch
        im=Image.open(out/(hand+'.png')).convert('RGBA')
        x0,y0,x1,y1=im.getchannel('A').getbbox()
        scale=min(615/(x1-x0),480/(y1-y0))
        dx=x+(cw-(x1-x0)*scale)/2-x0*scale
        dy=y+30+(480-(y1-y0)*scale)/2-y0*scale
        svg.append(f'<image x="{dx:.2f}" y="{dy:.2f}" width="{im.width*scale:.2f}" height="{im.height*scale:.2f}" xlink:href="{hand}.png"/>')
        line(x+25,x+cw-25,y+545,'#ced7d5')
        text(x+28,y+605,name,44,'#1b323d',True)
        digits=sum(t is not None for t in layout[hand]['tips'])
        motors=len(layout[hand]['motors'])
        text(x+28,y+646,f'{digits} digits   /   {motors} active motor slots',27,'#49636c')
        t=im.crop((x0,y0,x1,y1))
        t.thumbnail((203,132),Image.Resampling.LANCZOS)
        thumbs.paste(t,(n%3*216+(216-t.width)//2,n//3*138+(138-t.height)//2),t)
    line(94,width-99,1635,'#819690')
    text(94,1687,'USD visual meshes   /   v7 nominal joint targets   /   each view fitted to its hand',28,'#526971')
    svg.append('</svg>')
    (out/'six-hands.svg').write_text('\n'.join(svg))
    for ext,flags in [('pdf',[]),('png',['--export-width=2440'])]:
        subprocess.run(['inkscape','six-hands.svg','--export-filename=six-hands.'+ext,*flags],cwd=out,check=True)
    thumbs.save(out/'morphologies.jpg',quality=95,subsampling=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,default=HERE)
    parser.add_argument("--width",type=int,default=1024)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--hands",nargs="*",default=list(HAND_NAMES))
    parser.add_argument("--compose-only",action="store_true",help="Rebuild sheet and thumbnails from the six existing PNGs.")
    parser.add_argument("--threads",type=int,default=12)
    args=parser.parse_args()
    mi.set_variant('llvm_ad_rgb')
    dr.set_thread_count(args.threads)
    args.output.mkdir(exist_ok=True,parents=True)
    row=json.loads((args.source/"six_hand/layout.json").read_text())
    if args.compose_only:
        compose(args.output,row)
        return
    conf=literal_config(args.source/"six_hand/config.py")
    records={}
    for h in args.hands:
        parts,r,u,l,record=usd_scene(args.source,h,conf,row)
        img=draw_hand(parts,r,u,l,args.width,args.samples)
        img.save(args.output/(h+'.png'),optimize=True)
        records[h]=record
        print(h,record,flush=True)
    if len(records)==6:
        (args.output/'geometry-provenance.json').write_text(json.dumps(records,indent=2)+'\n')
        compose(args.output,row)


if __name__=='__main__':
    main()
