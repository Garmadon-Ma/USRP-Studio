"""Build the on-screen list after checking every distinct 16-block window."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import argparse

import numpy as np
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from usrp_studio.labview_compat import (symbol_map, root_raised_cosine_taps,
    _fractional_coefficients, _qam_corner_decisions)
from usrp_studio.recovery import recover_constellation


def scan(z, starts, mod, workers):
    c = ct.CDLL(str(here / "libwindow_scan.so")).scan
    ptr, num = ct.c_void_p, ct.c_int
    c.restype = None
    c.argtypes = [ptr,num,ptr,num,ptr,num,num,ct.c_double,ptr,ptr,ptr,ptr,num]
    pts = symbol_map(mod)
    qam = mod.endswith("QAM")
    threshold = _qam_corner_decisions(pts)[1] if qam else np.inf
    h = root_raised_cosine_taps()
    coeff = _fractional_coefficients()
    out = np.zeros(len(starts), np.uint8)
    info = np.zeros((len(starts),4), np.float64)
    assert z.dtype==np.complex64 and z.flags.c_contiguous and z.shape[1]==1024
    assert starts.dtype==np.int32 and starts.flags.c_contiguous
    assert starts.min()>=0 and starts.max()<=len(z)-16
    c(z.ctypes.data,len(z),starts.ctypes.data,len(starts),pts.ctypes.data,len(pts),
      int(qam),threshold,h.ctypes.data,coeff.ctypes.data,out.ctypes.data,info.ctypes.data,workers)
    return out, info


def reference(z, start, mod):
    a = max(0, int(start)*1024-128)
    b = (int(start)+16)*1024+128
    r = recover_constellation(z.ravel()[a:b],400000,
        dict(modulation=mod,sps=16,alpha=.5,filter_span=4))
    return int(r.locked), (r.decision_error_rms, r.frequency_offset_hz, r.timing_offset_samples)


def main(args):
    raw=(args.root/"manifest.json").read_bytes()
    rows=json.loads(raw)["records"]
    args.dest.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    seen=set()
    for idx,row in enumerate(rows):
        mod=row["mod"]
        if args.probe and mod in seen:
            continue
        seen.add(mod)
        path=args.root/row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(path)
        z=np.load(path,allow_pickle=False)
        assert len(z)==row["count"] and len(z)>=16
        f=args.dest/(row["sha256"]+".npz")
        if not args.probe and f.exists():
            continue
        starts=np.arange(len(z)-15,dtype=np.int32)
        t0=time.monotonic()
        out,info=scan(z,starts,mod,args.workers)
        t1=time.monotonic()
        choices=np.unique([0,len(out)-1,(len(z)-1)//2-8, *np.linspace(0,len(out)-1,9,dtype=int)]) if args.probe else []
        deltas=[]
        for i in choices:
            lock,display=reference(z,i,mod)
            deltas.append(abs(info[i,:3]-display))
            if lock!=out[i] or deltas[-1][0]>1e-7:
                print('difference',mod,i,lock,display,out[i],info[i],flush=True)
        if not args.probe:
            with f.with_suffix('.tmp').open('wb') as stream:
                np.savez(stream,mask=out,info=info)
            f.with_suffix('.tmp').replace(f)
        print(idx,mod,len(out),out.sum(),round(t1-t0,3),round(time.monotonic()-t,2),
              np.max(deltas,axis=0) if deltas else "",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--probe",action="store_true")
    ap.add_argument("--workers",type=int,default=8)
    main(ap.parse_args())


