#!/bin/bash
#BSUB -J rugd_deeplabv3
#BSUB -q gpu_compute                             # ✅ correct queue
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -M 32000
#BSUB -W 48:00
#BSUB -o /home/thaikkattil/segmentation_deep_v3/logs/job_output.log
#BSUB -e /home/thaikkattil/segmentation_deep_v3/logs/job_error.log

echo "Job started : $(date)"
echo "Node        : $(hostname)"
nvidia-smi

cd /home/phd_li/Evin/projects/segmentation_deep_v3

python3 -c "
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"

echo "Starting training..."
python3 -u train.py
echo "Job finished: $(date)"