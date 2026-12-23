set -e
cd ./data/USRPStudio_Recovered_1024
export CUDA_VISIBLE_DEVICES=0 USRP_EAGER_ONLY=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pythonbin=~/anaconda3/bin/python
if [ "modulation" = modulation ];then
  while kill -0 1979185 2>/dev/null && ! test -s manifest.json; do sleep 15; done
  test -s manifest.json
  cp -n manifest.json all_recovered.json
  "$pythonbin" training/select_recovered.py all_recovered.json checked.json
  cmp checked.json selected.json
  cp checked.json manifest.json
fi
"$pythonbin" training/train_resnet18.py . models modulation --epochs 6 --batch 1024 > modulation.log 2>&1
"$pythonbin" training/resnet_reference.py . models modulation ref
"$pythonbin" training/evaluate_fp32.py . models modulation ref

