#!/usr/bin/env bash

# python -m src.main --lambda_align 0 --use_pairwise 0  --lr 0.02 --seeds "161,202,303,404,515"

# python -m src.main --lambda_align 0.001 --use_pairwise 0  --lr 0.010 #--seeds "161,202,303,404,515"

python -m src.main --lambda_align 0.00 --use_pairwise 1 --seed 1 --lr 0.011  #"161,202,303,404,515"

# python -m src.main --lambda_align 0.00 --use_pairwise 1  --lr 0.010   #  --seeds "161,202,303,404,515"