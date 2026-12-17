from __future__ import annotations
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import numpy as np
from scipy.spatial import cKDTree

# Equal Earth, spherical equations (Savric, Patterson and Jenny, 2019).
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
M = np.sqrt(3.)/2.
EARTH_KM = 6371.0088
EPS = 1e-12

# Category numbers in every exported class array.
OPEN, LAND, SEA_ICE, SHELF, MISSING, OUTSIDE = 0,1,2,3,4,255

# Exact block transform from Kayhan Momeni's vis_llc.py:
# https://github.com/kayhan-momeni-1995/Trillium-Scripts/blob/main/vis_llc.py
def _llc2rect_vectors_cgrid(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Map C-grid U,V (NX x 13*NX) onto rectangular (4*NX x 4*NX) and rotate components
    appropriately for the cap faces so arrows remain physically correct.

    Faces 1–7 copy directly into their rectangular slots.
    Faces 8–13 follow the same reshape/transpose and column-flip as llc.llc2rect()
    for scalars, with a component swap (u<->v) to account for the 90° rotation.
    """
    if U.ndim != 2 or V.ndim != 2:
        raise ValueError("U and V must be 2D arrays")
    NX, NY = U.shape
    if V.shape != (NX, NY) or NY != 13 * NX:
        raise ValueError(f"Expected shape (NX, 13*NX); got U{U.shape}, V{V.shape}")

    RU = np.zeros((4*NX, 4*NX), dtype=np.float64)
    RV = np.zeros((4*NX, 4*NX), dtype=np.float64)

    # Faces 1–3 (top band): direct
    RU[0:NX, 0:3*NX] = U[:, 0:3*NX]
    RV[0:NX, 0:3*NX] = V[:, 0:3*NX]

    # Faces 4–6 (second band, left 3*NX): direct
    RU[NX:2*NX, 0:3*NX] = U[:, 3*NX:6*NX]
    RV[NX:2*NX, 0:3*NX] = V[:, 3*NX:6*NX]

    # Face 7 (second band, rightmost NX): direct
    RU[NX:2*NX, 3*NX:4*NX] = U[:, 6*NX:7*NX]
    RV[NX:2*NX, 3*NX:4*NX] = V[:, 6*NX:7*NX]

    # Faces 8–10 (third band): reshape/transpose like llc2rect, then swap components,
    # then apply the same column flip as the scalar path.
    blkU = np.asfortranarray(U[:, 7*NX:10*NX])
    blkV = np.asfortranarray(V[:, 7*NX:10*NX])
    tmpU = blkU.reshape((3*NX, NX), order="F").T      # (NX, 3*NX)
    tmpV = blkV.reshape((3*NX, NX), order="F").T
    RU[2*NX:3*NX, 0:3*NX] =  tmpV[:, ::-1]            # u <- v, then flip columns
    RV[2*NX:3*NX, 0:3*NX] =  tmpU[:, ::-1]            # v <- u

    # Faces 11–13 (fourth band): same treatment
    blkU = np.asfortranarray(U[:, 10*NX:13*NX])
    blkV = np.asfortranarray(V[:, 10*NX:13*NX])
    tmpU = blkU.reshape((3*NX, NX), order="F").T
    tmpV = blkV.reshape((3*NX, NX), order="F").T
    RU[3*NX:4*NX, 0:3*NX] =  tmpV[:, ::-1]
    RV[3*NX:4*NX, 0:3*NX] =  tmpU[:, ::-1]

    return RU, RV

def llc_module():
    try:
        import llc
    except ImportError as e:
        raise SystemExit("Load the Python environment/PYTHONPATH used by vis_llc.py (module llc is required).") from e
    return llc


def read_compact(path: Path, nx: int, precision: str, *, surface=False):
    """Big-endian raw compact LLC, as read by llc.readbin/quikread.
    Only read record 1 (surface) for 3-D velocity files. The input is
    x-fast (Fortran order), shape (nx, 13*nx), and contains no record headers.
    A 2-D ancillary file must contain exactly one record.
    """
    n = 13*nx*nx
    size = path.stat().st_size
    if precision == "auto":
        if surface:
            raise ValueError("Specify velocity precision explicitly for a multi-level file.")
        if size not in (4*n,8*n):
            raise ValueError(f"{path}: expected one 2-D LLC record ({4*n} or {8*n} bytes); got {size}.")
        precision = "real*4" if size == 4*n else "real*8"
    dtype = np.dtype(">f4" if precision == "real*4" else ">f8")
    record_bytes = n*dtype.itemsize
    if size < record_bytes or size % record_bytes or (not surface and size != record_bytes):
        raise ValueError(f"{path}: {size} bytes incompatible with {precision}, nx={nx}, one-record size {record_bytes}.")
    # memmap avoids loading ~10 GB per 173-level velocity file.
    out = np.memmap(path, dtype=dtype, mode="r", shape=(nx,13*nx), order="F")
    return np.asarray(out,dtype=np.float32)


def check_mapping(llc):
    """Reject any llc2rect installed version inconsistent with vis_llc.py."""
    nx = 4
    tag = np.arange(1,13*nx*nx+1,dtype=float).reshape((nx,13*nx),order="F")
    a = np.asarray(llc.llc2rect(tag))
    ur,vr = _llc2rect_vectors_cgrid(tag,np.zeros_like(tag))
    b = np.hypot(ur,vr)
    if a.shape!=b.shape or not np.array_equal(a[b>0],b[b>0]):
        raise ValueError("Installed llc.llc2rect scalar mapping does not align with the vis_llc.py vector mapping. Please send this error and your llc.py.")
    if np.any(np.isfinite(a[b==0]) & (a[b==0]!=0)):
        raise ValueError("Unexpected nonzero values in the rectangular padding.")


def rect(llc, field):
    out = np.asarray(llc.llc2rect(field))
    nx = field.shape[0]
    if out.shape!=(4*nx,4*nx):
        raise ValueError(f"llc2rect gave {out.shape}; expected {(4*nx,4*nx)}.")
    return out


def load_sources(args):
    llc = llc_module()
    check_mapping(llc)
    nx = args.nx
    print(f"Reading top layer, nx={nx}; velocity precision={args.prec}",flush=True)
    U = read_compact(args.u,nx,args.prec,surface=True)
    V = read_compact(args.v,nx,args.prec,surface=True)
    Ur,Vr = _llc2rect_vectors_cgrid(U,V)
    del U,V
    speed = np.hypot(Ur,Vr).astype(np.float32)
    del Ur,Vr
    # SAME scalar remapping as the user's visualizer, including face-7 cap.
    # Use a mapped indicator to distinguish the 13 physical tiles from padding.
    valid = rect(llc,np.ones((nx,13*nx),dtype=np.float32)) > 0.5
    lon = rect(llc,read_compact(args.xc,nx,args.grid_prec))
    lat = rect(llc,read_compact(args.yc,nx,args.grid_prec))
    valid &= np.isfinite(lon)&np.isfinite(lat)&(np.abs(lat)<=90.0001)&(np.abs(lon)<=720)
    if np.count_nonzero(valid)<13*nx*nx*.90:
        raise ValueError("Too few valid LLC geographic coordinates. Check XC/YC precision and grid.")
    print(f"Valid physical grid coordinates: {np.count_nonzero(valid):,}/{13*nx*nx:,}",flush=True)
    labels = np.full(speed.shape,OPEN,dtype=np.uint8)
    labels[~np.isfinite(speed)] = MISSING
    # Exactly the active z=0 overlay inequalities/order of vis_llc.py:
    # sea ice first, ice shelf second, bathymetry/land last.
    # At the upper interface RF(1)=0 m, no RF file is needed.
    hi = rect(llc,read_compact(args.sea_ice,nx,args.grid_prec))
    if np.nanmax(hi)<=EPS:
        print("WARNING: no positive sea-ice thickness in the provided snapshot.",flush=True)
    labels[np.isfinite(hi)&(np.abs(hi)>EPS)&(-hi<=0)]=SEA_ICE
    del hi
    draft = rect(llc,read_compact(args.ice_shelf,nx,args.grid_prec))
    if not np.any(np.isfinite(draft)&(draft<0)):
        raise ValueError("No negative ice-shelf draft values; check file/sign convention.")
    labels[np.isfinite(draft)&(draft<=0)&(np.abs(draft)>EPS)]=SHELF
    del draft
    bathy = rect(llc,read_compact(args.bathy,nx,args.grid_prec))
    if not np.any(np.isfinite(bathy)&(bathy<0)):
        raise ValueError("Bathymetry must contain negative ocean depths.")
    labels[np.isfinite(bathy)&(bathy>=0)]=LAND
    labels[~np.isfinite(bathy)]=MISSING
    del bathy
    # If one of the mask fields contains non-finite values they are not automatically
    # treated as a valid mask. The bathymetry must be finite for classified cells.
    # True zero speed in open water is retained rather than equated to land.
    subs = (slice(None,None,args.stride),slice(None,None,args.stride))
    ok = valid[subs]
    # Flatten ALL fields in precisely the same order (no independent transposes).
    xx = lon[subs][ok].astype(np.float64)
    yy = np.clip(lat[subs][ok].astype(np.float64),-90,90)
    ss = speed[subs][ok]
    cc = labels[subs][ok]
    del valid,lon,lat,speed,labels
    print("Tile-aware source classes:",{int(k):int(v) for k,v in zip(*np.unique(cc,return_counts=True))},flush=True)
    # Nearest comparisons on the sphere are seamless at the dateline and pole.
    print(f"Building geographic index from {len(xx):,} cells (stride {args.stride})...",flush=True)
    xyz = unit_xyz(xx,yy)
    tree = cKDTree(xyz,copy_data=False)
    del xx,yy
    return tree,ss,cc


def unit_xyz(lon,lat):
    lam,phi = np.deg2rad(lon),np.deg2rad(lat)
    c = np.cos(phi)
    return np.column_stack((c*np.cos(lam),c*np.sin(lam),np.sin(phi)))


def theta_derivative(t):
    return A1+3*A2*t*t+7*A3*t**6+9*A4*t**8


def eqearth_forward(lon_relative,lat):
    """Unit sphere; longitude relative to center in degrees [-180,180]."""
    phi = np.deg2rad(lat)
    t = np.arcsin(M*np.sin(phi))
    x = np.deg2rad(lon_relative)*np.cos(t)/(M*theta_derivative(t))
    y = t*(A1+A2*t*t+A3*t**6+A4*t**8)
    return x,y


def eqearth_inverse(x,y,lon0):
    """Only evaluate latitude and longitude for points within the map outline."""
    t = y/A1
    for _ in range(8):
        t -= (t*(A1+A2*t*t+A3*t**6+A4*t**8)-y)/theta_derivative(t)
    inside = np.abs(t)<=np.pi/3+1e-10
    sine_phi = np.sin(t)/M
    lat = np.rad2deg(np.arcsin(np.clip(sine_phi,-1,1)))
    lam = x*M*theta_derivative(t)/np.cos(t)
    inside &= np.abs(lam)<=np.pi+1e-10
    lon = (np.rad2deg(lam)+lon0+180)%360-180
    return lon,lat,inside


def remap(tree,src_speed,src_class,lon,lat,inside,workers,max_km):
    shape=lon.shape
    result=np.full(shape,np.nan,dtype=np.float32)
    category=np.full(shape,OUTSIDE,dtype=np.uint8)
    nearest=np.full(shape,np.nan,dtype=np.float32)
    # Use bounded query chunks to limit memory.
    select=np.flatnonzero(inside.ravel())
    xf,yf=lon.ravel(),lat.ravel()
    rf,cf,df=result.ravel(),category.ravel(),nearest.ravel()
    for start in range(0,len(select),200_000):
        inds=select[start:start+200_000]
        q=unit_xyz(xf[inds],yf[inds])
        dist,idx=tree.query(q,k=1,workers=workers)
        km=2*EARTH_KM*np.arcsin(np.minimum(dist/2,1))
        df[inds]=km
        cls=src_class[idx].copy()
        cls[km>max_km]=MISSING
        v=src_speed[idx].copy()
        # Ocean speed beneath sea ice is preserved in the file; labels override colors.
        v[(cls!=OPEN)&(cls!=SEA_ICE)]=np.nan
        cf[inds]=cls
        rf[inds]=v
    return result,category,nearest


def centers(lo,hi,n):
    edges=np.linspace(lo,hi,n+1)
    return (edges[:-1]+edges[1:])/2


def make_grids(args,tree,ss,cc):
    xmax=float(eqearth_forward(180.,0.)[0])
    ymax=float(eqearth_forward(0.,90.)[1])
    h=max(2,round(args.width*ymax/xmax))
    x=centers(-xmax,xmax,args.width)
    y=centers(-ymax,ymax,h)
    X,Y=np.meshgrid(x,y)
    lon,lat,inside=eqearth_inverse(X,Y,args.central_longitude)
    speed,cls,dist=remap(tree,ss,cc,lon,lat,inside,args.workers,args.max_nearest_km)
    # Projected coordinates are cell centers ordered S->N, W->E.
    polelat=np.linspace(-90,90,361)
    lons=np.linspace(-180,180,361)
    # Complete outline includes both polar edges (non-point poles in Equal Earth).
    outline_lon=np.r_[np.full(361,-180.),lons,np.full(361,180.),lons[::-1]]
    outline_lat=np.r_[polelat,np.full(361,90.),polelat[::-1],np.full(361,-90.)]
    ox,oy=eqearth_forward(outline_lon,outline_lat)
    # Equatorial Pacific inset in equirectangular coordinates, 140E--75W.
    ilon=centers(140.,285.,args.inset_width)
    ilat=centers(-20.,20.,max(2,round(args.inset_width*40/145)))
    IX,IY=np.meshgrid(ilon,ilat)
    isp,icl,idist=remap(tree,ss,cc,IX,IY,np.ones(IX.shape,bool),args.workers,args.max_nearest_km)
    for name,values,cats,dis in (("global",speed,cls,dist),("inset",isp,icl,idist)):
        print(name,values.shape,"classes", {int(k):int(v) for k,v in zip(*np.unique(cats,return_counts=True))},flush=True)
        missing_fraction=np.count_nonzero(cats==MISSING)/max(1,np.count_nonzero(cats!=OUTSIDE))
        print(f"  Missing fraction {missing_fraction:.6%}; nearest distance median={np.nanmedian(dis):.2f} km, p99={np.nanpercentile(dis,99):.2f} km.",flush=True)
        if missing_fraction>0.005:
            print("  WARNING: >0.5% of map is missing. Check field files / grid or reduce stride.",flush=True)
    return dict(global_x=x,global_y=y,global_speed=speed,global_class=cls,
                global_nearest_km=dist,outline_x=ox,outline_y=oy,
                inset_lon=ilon,inset_lat=ilat,inset_speed=isp,inset_class=icl,
                inset_nearest_km=idist,global_extent=np.array([-xmax,xmax,-ymax,ymax]),
                inset_extent=np.array([140,285,-20,20],float))


def iteration_from_path(path):
    m=re.search(r'([0-9]{10})\.data$',path.name)
    return None if m is None else m.group(1)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("u",type=Path,help="U velocity binary, surface or full depth")
    p.add_argument("v",type=Path,help="V velocity binary, same snapshot as U")
    p.add_argument("--xc",type=Path,required=True,help="XC tracer cell-center longitudes (degrees)")
    p.add_argument("--yc",type=Path,required=True,help="YC tracer cell-center latitudes (degrees)")
    p.add_argument("--bathy",type=Path,required=True,help="Model bathymetry (negative ocean depths; zero land)")
    p.add_argument("--ice-shelf",type=Path,required=True,help="Model ice-shelf draft (negative; zero absent)")
    p.add_argument("--sea-ice",type=Path,required=True,help="Sea ice effective thickness, e.g. SIheff.NNNNNNNNNN.data")
    p.add_argument("--nx",type=int,default=1080)
    p.add_argument("--prec",choices=["real*4","real*8"],default="real*4",help="U/V input precision (match your vis_llc.py command)")
    p.add_argument("--grid-prec",choices=["auto","real*4","real*8"],default="auto",help="2-D ancillary precision; auto uses exact file size independently for each")
    p.add_argument("--timestamp",required=True,help="Actual simulation snapshot time, ISO format e.g. 2023-09-14T00:00:00; do not infer using the wrong deltaT")
    p.add_argument("--run",required=True,help="Simulation/run name, e.g. opt2")
    p.add_argument("--central-longitude",type=float,default=180.,help="Equal Earth central meridian, degrees east (default Pacific-centered)")
    p.add_argument("--width",type=int,default=1440,help="Global projected columns; rows maintain equal x/y spacing")
    p.add_argument("--inset-width",type=int,default=900,help="Equatorial Pacific inset columns")
    p.add_argument("--stride",type=int,default=1,help="Source cell sampling stride. Use 1 for final, 2-4 only for low-memory tests.")
    p.add_argument("--workers",type=int,default=int(os.environ.get("SLURM_CPUS_PER_TASK","1")),help="KD-tree query threads; match allocated CPUs")
    p.add_argument("--max-nearest-km",type=float,default=100.,help="Mark output cells farther from original grid as missing")
    p.add_argument("-o","--output",type=Path,default=Path("paper3_surface_speed.npz"))
    a=p.parse_args()
    if a.nx<2 or a.width<32 or a.inset_width<32 or a.stride<1 or a.workers<1 or a.max_nearest_km<=0:
        p.error("Invalid grid, output size, stride, thread count, or distance cutoff")
    if not np.isfinite(a.central_longitude):
        p.error("Nonfinite center")
    stamp=dt.datetime.fromisoformat(a.timestamp.replace("Z","+00:00"))
    if stamp.year != 2023 and stamp != dt.datetime(2024, 1, 1):
        p.error("Choose a 2023 snapshot for this manuscript.")
    tags={t for t in map(iteration_from_path,(a.u,a.v,a.sea_ice)) if t is not None}
    if len(tags)>1:
        p.error(f"U, V and sea-ice filenames do not identify the same iteration: {sorted(tags)}")
    tree,ss,cc=load_sources(a)
    grids=make_grids(a,tree,ss,cc)
    metadata=dict(schema="paper3-surface-speed-v1",run=a.run,timestamp=stamp.isoformat(),
                  iterations=sorted(tags),nx=a.nx,source_stride=a.stride,
                  projection="Equal Earth (unit sphere)",central_longitude=a.central_longitude,
                  velocity_precision=a.prec,grid_precision=a.grid_prec,
                  units="m s-1",source_field="hypot(U,V) at level 1, compact indices paired as in vis_llc.py; not explicitly C-grid centered",
                  data_order="row increases northward, column increases eastward; x/y arrays are cell centers",
                  interpolation="spherical nearest grid-cell center, includes land and ice categories",
                  maximum_nearest_km=a.max_nearest_km,
                  category_codes={"0":"open water","1":"land","2":"sea ice","3":"ice shelf","4":"missing","255":"outside projection"},
                  overlay_priority="land > ice shelf > sea ice > open water",
                  inputs={k:str(getattr(a,k)) for k in ("u","v","xc","yc","bathy","ice_shelf","sea_ice")})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.suffix!=".npz":
        p.error("Output must have .npz extension")
    np.savez_compressed(a.output,**grids,metadata_json=np.array(json.dumps(metadata)))
    with np.load(a.output,allow_pickle=False) as z:
        assert z["global_speed"].shape==z["global_class"].shape
        assert z["inset_speed"].shape==z["inset_class"].shape
    print(f"Return this file: {a.output.resolve()} ({a.output.stat().st_size/1024**2:.2f} MiB)",flush=True)

if __name__=="__main__":
    main()
