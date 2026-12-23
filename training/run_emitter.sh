set -e
cd ./data/USRPStudio_Recovered_1024
export CUDA_VISIBLE_DEVICES=2 USRP_EAGER_ONLY=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pythonbin=~/anaconda3/bin/python
if [ "emitter" = emitter ]; then
    mkdir -p bpsk_data
    for part in train val test;do ln -sfn ../$part bpsk_data/$part; done
    cp selected.json bpsk_data/manifest.json
    data=bpsk_data
else
    data=.
  while kill -0 1979185 2>/dev/null && ! test -s manifest.json; do sleep 15; done
  test -s manifest.json
  cp -n manifest.json all_recovered.json
  "$pythonbin" training/select_recovered.py all_recovered.json checked.json
  cmp checked.json selected.json
  cp checked.json manifest.json
fi
"$pythonbin" training/train_resnet18.py $data models emitter --epochs 12 --batch 1024 > emitter.log 2>&1
"$pythonbin" training/resnet_reference.py $data models emitter ref
"$pythonbin" training/evaluate_fp32.py $data models emitter ref

