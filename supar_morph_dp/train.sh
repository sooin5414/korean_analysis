#!/bin/bash

cd /data/edutem/sooine/korean_analysis

# Enable CUDA error debugging
export CUDA_LAUNCH_BLOCKING=1

# Train morpheme-level dependency parser
/data/edutem/.cache/pypoetry/virtualenvs/korean-analyzer-XfY2mp8P-py3.12/bin/python -m supar.cmds.biaffine_dep \
  --path supar_morph_dp/model.pth \
  --device 0 \
  --conf supar_morph_dp/train_config.ini \
  train \
  --train supar_morph_dp/klue-train-morph.conllu \
  --dev supar_morph_dp/klue-dev-morph.conllu \
  --test supar_morph_dp/klue-dev-morph.conllu \
  --bert klue/roberta-base \
  --encoder bert \
  --build
