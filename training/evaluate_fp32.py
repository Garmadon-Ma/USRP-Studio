"""Re-evaluate the chosen checkpoint in full FP32, without updating weights or BN."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from train_resnet18 import LABELS, ResNet18, read_data, evaluate

def main(root, folder, task, output):
    report = json.loads((folder/(task+'.json')).read_text())
    model = folder/(task+'.npz')
    assert hashlib.sha256(model.read_bytes()).hexdigest() == report['model_sha256']
    raw = (root/'manifest.json').read_bytes()
    assert hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == report['manifest_sha256']
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.12)
    net = ResNet18(len(LABELS[task])).to('cuda',memory_format=torch.channels_last)
    with np.load(model,allow_pickle=False) as weights:
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in net.state_dict() if k in weights})
    test=read_data(root,json.loads(raw)['records'],task,'test')
    _,matrix=evaluate(net,task,test,512)
    cm=np.array(matrix)
    result=dict(task=task,model_sha256=report['model_sha256'],precision="FP32",labels=report["labels"],
                test=int(cm.sum()),correct=int(cm.trace()),accuracy=float(cm.trace()/cm.sum()),confusion=matrix)
    print(result,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    (output/(task+'_fp32.json')).write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("models",type=Path)
    parser.add_argument("task",choices=LABELS)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.root,args.models,args.task,args.output)
