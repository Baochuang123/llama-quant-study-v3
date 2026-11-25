#!/usr/bin/env bash
#SBATCH --job-name=llama-v3
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

case "${1:-}" in
    E0|legacy:E0) entry=run00_fp16.py ;;
    E1) entry=run01_naive_kv4.py ;;
    E2) entry=run02_smoothattention_kv4.py ;;
    E3) entry=run03_paired_rtn_w4.py ;;
    E4) entry=run04_paired_awq_w4.py ;;
    E5) entry=run05_paired_awq_bitmod.py ;;
    E6) entry=run06_paired_bitmod_int8.py ;;
    E7) entry=run07_paired_bitmod_fp8.py ;;
    legacy:E1) entry=run01_qserve_kv4.py ;;
    legacy:E2) entry=run02_w4_rtn.py ;;
    legacy:E3) entry=run03_awq_w4.py ;;
    legacy:E4) entry=run04_bitmod_w4.py ;;
    legacy:E5) entry=run05_w4a8_int8.py ;;
    legacy:E6) entry=run06_w4a8_fp8_e4m3.py ;;
    E1a|legacy:E1a) entry=run01a_naive_kv4.py ;;
    E1b|legacy:E1b) entry=run01b_paired_smooth_kv4.py ;;
    E2b|legacy:E2b) entry=run02b_paired_rtn_w4.py ;;
    E3b|legacy:E3b) entry=run03b_paired_awq_w4.py ;;
    E4b|legacy:E4b) entry=run04b_paired_bitmod_w4.py ;;
    E4c|legacy:E4c) entry=run04c_awq_bitmod.py ;;
    E4d|legacy:E4d) entry=run04d_paired_awq_bitmod.py ;;
    E5b|legacy:E5b) entry=run05b_e4d_int8.py ;;
    E6b|legacy:E6b) entry=run06b_e4d_fp8_e4m3.py ;;
    *) echo "Usage: sbatch slurm/run.sbatch {E0..E7|legacy:<old-ID>} [experiment options]" >&2
       exit 2 ;;
esac
shift
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/.cache/llama-quant-study-v3/huggingface"
export AWQ_PYTHON="${AWQ_PYTHON:-$HOME/.conda/envs/llm_awq/bin/python}"
exec "$HOME/.conda/envs/llm_quant/bin/python" "experiments/$entry" "$@"
