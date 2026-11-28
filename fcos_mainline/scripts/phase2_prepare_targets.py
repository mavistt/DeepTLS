from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from phase2_common import point_in_polygon, polygon_centroid


def shoelace(points):
    return abs(sum(x0*y1-x1*y0 for (x0,y0),(x1,y1) in zip(points,points[1:]+points[:1])))/2.0


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",required=True); ap.add_argument("--out",required=True); a=ap.parse_args(); root=Path(a.root); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    clean=root/"data/TLS_Instance_Clean_v1"; rows=list(csv.DictReader((clean/"all_labeled.csv").open(encoding="utf-8-sig",newline=""))); by={r["WSI_ID"]:r for r in rows}; ann=list(csv.DictReader((clean/"annotation_manifest.csv").open(encoding="utf-8-sig",newline="")))
    center_fields=["WSI_ID","Instance_ID","Class","Center_X","Center_Y","Source_Polygon_ID","Center_Method","Split"]
    with (out/"center_annotations.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=center_fields); w.writeheader()
        for r in ann:
            pts=[(float(p[0]),float(p[1])) for p in json.loads(r["Polygon_Points_JSON"])]
            x,y,method=polygon_centroid(pts)
            if not point_in_polygon(x,y,pts):
                bx=[float(r["XMin"]),float(r["YMin"]),float(r["XMax"]),float(r["YMax"])]
                candidates=[((bx[0]+bx[2])/2,(bx[1]+bx[3])/2),(sum(p[0] for p in pts)/len(pts),sum(p[1] for p in pts)/len(pts))]
                for xx,yy in candidates:
                    if point_in_polygon(xx,yy,pts): x,y,method=xx,yy,"interior_fallback"; break
            w.writerow({"WSI_ID":r["WSI_ID"],"Instance_ID":r["Instance_ID"],"Class":r["TLS_Class"],"Center_X":f"{x:.4f}","Center_Y":f"{y:.4f}","Source_Polygon_ID":f'{r["Source_XML"]}:{r["Source_Bndbox_Index"]}',"Center_Method":method,"Split":by[r["WSI_ID"]]["Split"]})
    geom_fields=["WSI_ID","Instance_ID","Split","Class_ID","Polygon_Area_px2","BBox_Area_px2","Polygon_BBox_Ratio","BBox_Width_FeatureCell","BBox_Height_FeatureCell","Center_Cell_X","Center_Cell_Y","Mask_Area_FeatureCell2"]
    geom=[]; collisions=Counter()
    for r in ann:
        m=by[r["WSI_ID"]]; patch=float(m["Patch_Size_Level0"]); pts=[(float(p[0]),float(p[1])) for p in json.loads(r["Polygon_Points_JSON"])]
        x,y,_=polygon_centroid(pts); w=max(1e-6,float(r["XMax"])-float(r["XMin"])); h=max(1e-6,float(r["YMax"])-float(r["YMin"])); cell=(math.floor(x/patch),math.floor(y/patch)); collisions[(r["WSI_ID"],cell)]+=1
        geom.append({"WSI_ID":r["WSI_ID"],"Instance_ID":r["Instance_ID"],"Split":m["Split"],"Class_ID":r["Class_ID"],"Polygon_Area_px2":shoelace(pts),"BBox_Area_px2":w*h,"Polygon_BBox_Ratio":shoelace(pts)/(w*h),"BBox_Width_FeatureCell":w/patch,"BBox_Height_FeatureCell":h/patch,"Center_Cell_X":cell[0],"Center_Cell_Y":cell[1],"Mask_Area_FeatureCell2":0.0})
    with (out/"resolution_audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=geom_fields); w.writeheader(); w.writerows(geom)
    repeated={f"{sid}|{cell[0]}|{cell[1]}":n for (sid,cell),n in collisions.items() if n>1}
    summary={"wsi_count":len(rows),"annotation_rows":len(ann),"center_annotations":len(ann),"center_cell_collision_groups":len(repeated),"center_cell_colliding_instances":sum(n for n in repeated.values()),"formal_manifest":str(clean/"all_labeled.csv"),"train_val_test":[str(clean/x) for x in ("train.csv","val.csv","test.csv")],"raw_polygon_source":str(clean/"annotation_manifest.csv"),"source_is_unchanged":True}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
