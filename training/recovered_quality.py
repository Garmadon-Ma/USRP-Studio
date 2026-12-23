"""Summarize stored LabVIEW symbol centers. Never fit gain, phase, timing or carrier."""
from pathlib import Path
import argparse,sys,json,csv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from usrp_studio.labview_compat import symbol_map


def measure(z,mod):
    x=z[:,::16].astype('D')
    points=symbol_map(mod)
    if mod.endswith('QAM'):
        side=int(np.sqrt(len(points)))
        scale=(side-1)*np.sqrt(2.)
        def level(x):
            return np.clip(2*np.rint((x*scale+side-1)/2),0,2*(side-1))/scale-(side-1)/scale
        ideal=level(x.real)+1j*level(x.imag)
    else:
        step=2*np.pi/len(points)
        ideal=np.exp(1j*(np.floor(np.angle(x)/step)+.5)*step)
    err=np.sum(abs(x-ideal)**2,axis=1)
    ref=np.sum(abs(ideal)**2,axis=1)
    return err,ref


def report(root,dest):
    out=[]
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['调制','发射机','采集编号','时间','集合','完整切片数','余点','归一化判决误差','窗口误差中位数','窗口误差95分位数','窗口误差超限段数','文件'])
        for r in json.loads((root/'manifest.json').read_bytes())['records']:
            z=np.load(root/r['file'],mmap_mode='r')
            m=r['mod']
            err,ref=measure(z,m)
            start=np.clip(np.arange(len(z))-8,0,len(z)-16)
            def roll(a):
                s=np.r_[0,np.cumsum(a)]
                return s[start+16]-s[start]
            e=np.sqrt(roll(err)/roll(ref))
            limit=.18 if m.endswith('QAM') else min(.25,.65*np.sin(np.pi/len(symbol_map(m))))
            row=[m,r['tx'],r['repeat'],r['stamp'],r['split'],len(z),r['tail'],np.sqrt(err.sum()/ref.sum()),*np.percentile(e,[50,95]),int(sum(e>=limit)),r['file']]
            writer.writerow(row)
            out.append(row)
    for m in sorted({row[0] for row in out}):
        rows=[row for row in out if row[0]==m]
        print(m,len(rows),sum(row[10] for row in rows),sum(row[5] for row in rows),'worst',[(r[1],r[2],round(r[7],4),r[10]) for r in sorted(rows,key=lambda x:-x[7])[:5]],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    report(args.root,args.dest)
