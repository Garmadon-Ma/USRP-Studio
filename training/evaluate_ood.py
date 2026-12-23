"""Evaluate existing checkpoints, calibrating ID scores on the visible validation split only."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from train_resnet18 import ResNet18, LABELS, prepare


def confidence(logits):
    x = logits.astype(np.float64)
    peak = x.max(1)
    total = np.exp(x - peak[:,None]).sum(1)
    return {"MSP": 1 / total, "EBO": peak + np.log(total)}


def evaluate(val, test, ood):
    threshold = float(np.quantile(val, .05))
    ranks = rankdata(np.r_[test, ood])
    n = len(test)
    auc = (ranks[:n].sum() - n*(n+1)/2) / (n*len(ood))
    return dict(threshold=threshold, auroc=float(auc),
                id_accept=float(np.mean(test >= threshold)), ood_reject=float(np.mean(ood < threshold)),
                ood_by_class=[float(np.mean(g < threshold)) for g in np.split(ood,2)])


def inputs(root, task, split, skip):
    folder = root/"识别切片"/("调制方式OOD" if task=="modulation" else "辐射源OOD")
    if split == "ood":
        rows = json.loads((folder/"manifest.json").read_bytes())["records"]
        assert len(rows)==200
        data = []
        for row in rows:
            p = folder/row["label"]/(str(row["number"])+".npy")
            assert hashlib.sha256(p.read_bytes()).hexdigest()==row["sha256"]
            data.append(np.load(p,allow_pickle=False))
        yield np.stack(data)
        return
    for row in json.loads((root/"manifest.json").read_bytes())["records"]:
        if row["split"]!=split or (row["tx"]!="T6" if task=="modulation" else row["mod"]!="BPSK"):
            continue
        assert row["source"].lower().startswith("data_r2_")
        p = root / row["file"]
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row["sha256"]
        data = np.load(p,allow_pickle=False)
        assert data.shape==(row["count"],1024) and data.dtype==np.complex64
        yield data[skip:]


@torch.inference_mode()
def main(root, models, out):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((root/"识别切片"/"浏览配置.json").read_bytes())
    assert cfg['manifest_sha256']==hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest()
    out.mkdir(exist_ok=True, parents=True)
    for task,epoch in (("modulation",1),("emitter",1),("modulation",4),("emitter",12)):
        start=time.time()
        model=models/("调制识别" if task=="modulation" else "辐射源识别")/f"ResNet18_第{epoch:02d}轮.npz"
        fingerprint=hashlib.sha256(model.read_bytes()).hexdigest()
        meta=json.loads(model.with_suffix(".json").read_bytes())
        assert meta["model_sha256"]==fingerprint and meta["manifest_sha256"]==cfg["manifest_sha256"]
        net=ResNet18(len(LABELS[task]))
        with np.load(model,allow_pickle=False) as w:
            assert tuple(w["labels"])==LABELS[task]
            weights={k:torch.from_numpy(w[k]) for k in net.state_dict() if k in w}
        net.load_state_dict(weights,strict=True)
        net=net.cuda().eval().to(memory_format=torch.channels_last)
        ood_dir=root/"识别切片"/("调制方式OOD" if task=="modulation" else "辐射源OOD")
        ood_digest=hashlib.sha256((ood_dir/"manifest.json").read_bytes()).hexdigest()
        results={}
        for split in ("ood","val","test"):
            replies=[]
            for x in inputs(root,task,split,cfg["skip_per_recording"]):
                for batch in torch.from_numpy(x.view('f').reshape(-1,1024,2)).split(512):
                    replies.append(net(prepare(batch,task)).cpu().numpy())
            logits=np.concatenate(replies)
            assert np.isfinite(logits).all()
            results[split]=confidence(logits)
            print(task,epoch,split,len(logits),round(time.time()-start,2),flush=True)
            if split=='val':
                np.savez_compressed(out/(fingerprint+'.npz'),task=task,sha256=fingerprint,
                                    manifest=cfg['manifest_sha256'],skip=cfg["skip_per_recording"],**results['val'])
        report={k:evaluate(results["val"][k],results["test"][k],results["ood"][k]) for k in ("MSP","EBO")}
        report.update(task=task,epoch=epoch,sha256=fingerprint,ood_manifest=ood_digest,
                      counts={key:len(v["MSP"]) for key,v in results.items()})
        print(report,flush=True)
        (out/f"{task}_{epoch}.json").write_text(json.dumps(report,indent=2))
        del net


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("root","models","out"):parser.add_argument(arg,type=Path)
    main(**vars(parser.parse_args()))
