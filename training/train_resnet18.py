"""ResNet-18 for 2 x 1024 IQ. A singleton height makes the 1D kernels NHWC-friendly."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import os
import sys
if os.environ.get("USRP_EAGER_ONLY") == "1":
    # This training path uses eager cuDNN and does not need the optional Triton compiler.
    sys.modules["triton"] = None
import torch
from torch import nn

LABELS = {"emitter": tuple(f"T{i}" for i in range(3,11)),
          "modulation": ("BPSK","QPSK","8PSK","16PSK","16QAM","64QAM")}


def conv(a,b,k,s=1):
    return nn.Conv2d(a,b,(1,k),stride=(1,s),padding=(0,k//2),bias=False)


class BasicBlock(nn.Module):
    def __init__(self,a,b,s):
        super().__init__()
        self.conv1=conv(a,b,3,s)
        self.bn1=nn.BatchNorm2d(b)
        self.conv2=conv(b,b,3)
        self.bn2=nn.BatchNorm2d(b)
        self.downsample=nn.Sequential(conv(a,b,1,s),nn.BatchNorm2d(b)) if s!=1 else nn.Identity()

    def forward(self,x):
        h=torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(h))+self.downsample(x))


class ResNet18(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.conv1=conv(2,64,7,2)
        self.bn1=nn.BatchNorm2d(64)
        self.pool=nn.MaxPool2d((1,3),(1,2),(0,1))
        a=64
        for i,b in enumerate((64,128,256,512),1):
            setattr(self,f"layer{i}",nn.Sequential(BasicBlock(a,b,1 if i==1 else 2),BasicBlock(b,b,1)))
            a=b
        self.fc=nn.Linear(a,classes)

    def forward(self,x):
        x=self.pool(torch.relu(self.bn1(self.conv1(x))))
        x=self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(x.mean((2,3)))


def read_data(root,rows,task,split):
    part=[r for r in rows if r["split"]==split and
          (r["tx"]=="T6" if task=="modulation" else r["mod"]=="BPSK")]
    if task=="modulation":
        assert len(part)=={"train":36,"val":12,"test":12}[split]
        assert set(r["mod"] for r in part)==set(LABELS[task])
    n=sum(r["count"] for r in part)
    # Keep the data on host RAM to avoid allocating the full dataset on a shared GPU.
    x=torch.empty((n,1024,2),dtype=torch.float32)
    y=torch.empty(n,dtype=torch.long)
    pos=0
    for r in part:
        path=root/r["file"]
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r["sha256"]:
            raise ValueError(f"Bad recording {path}")
        from io import BytesIO
        arr=np.load(BytesIO(raw),allow_pickle=False)
        assert arr.shape==(r["count"],1024) and arr.dtype==np.complex64
        end=pos+len(arr)
        x[pos:end].copy_(torch.from_numpy(arr.view('f').reshape(-1,1024,2)))
        y[pos:end]=LABELS[task].index(r["tx" if task=="emitter" else "mod"])
        pos=end
    print(task,split,n,"segments",len(part),"recordings",flush=True)
    return x,y


def prepare(x,task):
    x=x.to('cuda',non_blocking=True)
    if task=='modulation':
        x=x*torch.rsqrt(x.square().sum((1,2),keepdim=True).div(1024).clamp_min(1e-20))
    return x.transpose(1,2).unsqueeze(2)


@torch.inference_mode()
def evaluate(net,task,data,batch):
    net.eval()
    x,y=data
    pred=torch.cat([net(prepare(z,task)).argmax(1) for z in x.split(batch)]).cpu()
    k=len(LABELS[task])
    cm=torch.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    return float(cm.trace()/len(y)),cm.tolist()


def save_weights(net,task,path):
    params={k:v.cpu().numpy() for k,v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f,**params,labels=np.array(LABELS[task]),architecture='resnet18_iq',
                 normalization='rms' if task=='modulation' else 'identity',kind='recovered')
    path.with_suffix(".tmp").replace(path)


def main(args):
    torch.set_num_threads(5)
    torch.manual_seed(1024)
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    task=args.task
    raw=(args.root/'manifest.json').read_bytes()
    doc=json.loads(raw)
    assert (doc["kind"],doc["rate"],doc["length"])==("recovered",400000,1024)
    rows=doc["records"]
    assert all(row["source"].endswith("__recovered_real_I.csv") for row in rows)
    assert len({r["sha256"] for r in rows})==len(rows)
    for r in rows:
        assert (r["tx"],r["mod"],r["repeat"]) != ("T4","16QAM",5)
        assert r["split"]==("train" if r["repeat"]<=6 else "val" if r["repeat"]<=8 else "test")
        assert int(r["source"].split('/')[2])==r["repeat"]
    print(torch.__version__,torch.cuda.get_device_name(),task,args,flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/(task+'.npz')
    report=dict(task=task,kind="recovered",architecture="ResNet18-1D",seed=1024,device=torch.cuda.get_device_name(),
                labels=LABELS[task],manifest_sha256=hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest(),
                batch=args.batch,epochs=args.epochs,validation=[],lr=args.lr)
    report["transmitters"]=["T6"] if task=="modulation" else list(LABELS["emitter"])
    net=ResNet18(len(LABELS[task])).to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01,fused=True)
    x,y=read_data(args.root,rows,task,'train')
    val=read_data(args.root,rows,task,'val')
    report.update(train=len(x),val=len(val[0]))
    weights=(len(y)/len(LABELS[task])/torch.bincount(y).float()).cuda()
    loss=nn.CrossEntropyLoss(weight=weights)
    steps=math.ceil(len(y)/args.batch)
    best=-1.
    # Stop early without changing the original warmup/cosine schedule.
    run_epochs = args.epochs if args.stop_after is None else args.stop_after
    if not 1 <= run_epochs <= args.epochs:
        raise ValueError("stop-after must be between 1 and epochs")
    report.update(schedule_epochs=args.epochs, epochs=run_epochs)
    for epoch in range(run_epochs):
        net.train()
        t=time.time()
        total=torch.zeros(2,device='cuda')
        for i,idx in enumerate(torch.randperm(len(y)).split(args.batch)):
            progress=(epoch+i/steps)/args.epochs
            factor=min(1.,.1+progress/.07)*(.03+.97*(1+math.cos(math.pi*progress))/2)
            opt.param_groups[0]['lr']=args.lr*factor
            batch=prepare(x.index_select(0,idx),task)
            target=y[idx].cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=net(batch)
                cost=loss(z,target)
            cost.backward()
            opt.step()
            total[0]+=cost.detach()*len(idx)
            total[1]+=(z.detach().argmax(1)==target).sum()
            if (i+1)%100==0 or (epoch==0 and i in (0,9,39)):
                print(epoch+1,i+1,steps,round(time.time()-t,2),float(total[1])/((i+1)*args.batch),
                      round(torch.cuda.max_memory_reserved()/2**30,1),'GiB',flush=True)
        acc,cm=evaluate(net,task,val,args.batch)
        report['validation'].append(acc)
        print('epoch',epoch+1,'loss',float(total[0])/len(y),'train',float(total[1])/len(y),
              'val',acc,'seconds',round(time.time()-t,2),flush=True)
        if acc>best:
            best=acc
            report['best_epoch']=epoch+1
            save_weights(net,task,path)
        (args.out/(task+'.progress.json')).write_text(json.dumps(report,indent=2))
    del x,y,val
    with np.load(path,allow_pickle=False) as archive:
        net.load_state_dict({k:torch.from_numpy(archive[k]) for k in net.state_dict() if k in archive})
    test=read_data(args.root,rows,task,'test')
    acc,cm=evaluate(net,task,test,args.batch)
    report.update(test=len(test[0]),accuracy=sum(row[i] for i,row in enumerate(cm))/len(test[0]),
                  confusion=cm,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.out/(task+'.json')).write_text(json.dumps(report,indent=2))
    print("complete",task,report["best_epoch"],acc,cm,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('task',choices=LABELS)
    ap.add_argument('--batch',type=int,default=1024)
    ap.add_argument('--epochs',type=int,default=10)
    ap.add_argument('--stop-after',type=int,help='Stop after this many epochs of the original schedule')
    ap.add_argument('--lr',type=float,default=.002)
    main(ap.parse_args())
