#!/usr/bin/env bash
# Full-bench ablations: every ablation that was on a subset (50 / 146 / 216 images) on the 259 MICE-Bench images of
# Ours (4B_ICRS_rotation_mice). Each run only does the ids its old folder lacks, plus the ids that predate the
# 2026-11-07 target-word fix (paper/word_fix_ids.txt). Flags reproduce the old runs' args.json (checked against the
# parsers); only the model and dataset paths are this machine's. Existing results are skipped, so rerunning resumes.
#
#   ./run_full_ablation.sh                      every run, in the order below, on GPU 0
#   GPUS="0 1" ./run_full_ablation.sh           ids of each run split over GPUs 0 and 1
#   GPUS="0 1" ./run_full_ablation.sh own all   only these runs
#
# Output: results_micebench/mice_flux2_klein_steer_<exp>; logs: logs/full_<run>_gpu<k>.log.
# Copy the 8 folders to 3D-bench/baselines/ablation_full/ when done.
set -uo pipefail

MODEL="${MODEL:-/tmp2/b11705032/flux2/models/FLUX.2-klein-4B}"
DATA="${DATA:-../MIE_bench/mice_bench/}"   # same string as the 11-24 reruns, so 4B_ROT_anchor_own_rest can resume
read -r -a GPU_LIST <<< "${GPUS:-0}"
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs

IDS_own="02,03,06,29,33,47,51,85,92,94,98,102,111,163,183,240,253,261,263,264,269"  # 21
IDS_noctc="02,03,04,06,24,29,33,36,47,51,61,74,82,85,92,93,94,98,102,105,111,127,133,138,140,154,163,183,185,193,208,235,240,248,249,253,254,261,263,264,268,269,282"  # 43
IDS_all="02,03,04,06,24,29,33,36,47,51,82,85,92,94,98,102,111,127,138,154,155,156,157,158,159,161,162,163,164,165,166,168,171,172,173,174,175,176,177,178,180,181,182,183,184,185,187,188,190,192,193,194,195,196,197,198,199,201,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,224,225,226,228,229,231,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,252,253,254,256,257,258,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,282,283,284,285,286"  # 132
IDS_nocentre="00,02,03,04,05,06,07,08,09,10,11,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,31,32,33,34,36,37,39,41,42,43,44,45,46,47,48,49,50,51,52,53,55,58,59,60,61,62,63,64,65,66,67,68,69,70,71,73,74,75,76,77,79,80,81,82,83,84,85,86,87,88,89,90,92,93,94,96,98,100,101,102,103,105,106,108,109,110,111,112,113,114,116,117,119,120,122,123,124,126,127,129,131,132,133,134,135,136,137,138,140,141,142,144,146,148,149,150,151,152,153,154,155,157,158,159,161,163,165,166,168,172,173,174,175,177,180,181,182,183,184,185,187,190,192,193,195,197,198,201,204,205,208,209,210,212,213,215,216,217,218,219,221,225,226,228,231,233,234,235,236,237,238,239,240,242,243,244,245,246,247,248,249,252,253,254,257,258,260,261,262,263,264,265,267,268,269,270,271,272,273,275,276,277,278,280,282,283,284,285,286"  # 216
IDS_rot_add="00,02,03,05,06,07,08,09,10,11,12,13,14,15,17,18,19,20,22,23,25,27,28,29,30,31,32,33,34,37,39,41,42,43,44,45,46,47,48,49,50,51,52,53,55,58,59,60,61,62,63,64,65,66,67,68,69,70,71,73,74,75,76,77,79,80,81,83,84,85,86,87,88,89,90,92,93,94,96,98,100,101,102,103,105,106,108,109,110,111,112,113,114,116,117,119,120,122,123,124,126,129,131,132,133,134,135,136,137,140,141,142,144,146,148,149,150,151,152,153,154,155,157,158,159,161,163,165,166,168,172,173,174,175,177,180,181,182,183,184,185,187,190,192,193,195,197,198,201,204,205,208,209,210,212,213,215,216,217,218,219,221,225,226,228,231,233,234,235,236,237,238,239,240,242,243,244,245,246,247,248,249,252,253,257,258,260,261,262,263,264,265,267,268,269,270,271,272,273,275,276,277,278,280,282,283,284,285,286"  # 209

# run name | script | exp_name | ids | flags (verified against the old run's args.json)
RUNS=(
  "own|infer_flux2_rotate.py|4B_ROT_anchor_own_rest|$IDS_own|--use_masks --free_latent --free_context --ortho_local_tau 2.0 --bg_margin 1.0 --sem_ref target_centred --strict_masks --rot_ctc 0.9 --rot_src 0.25 --rot_bg 0.35 --rot_ins 0.2 --rot_ins_double 0.2 --ortho_steps 0,1 --src_steps 0,1,2,3 --sem_double 0,1,2,3,4"
  "noctc|infer_flux2_rotate.py|4B_ROT_noctc_rest|$IDS_noctc|--use_masks --free_latent --free_context --ortho_local_tau 2.0 --bg_margin 1.0 --sem_ref target --strict_masks --rot_ctc 0.0 --rot_src 0.25 --rot_bg 0.35 --rot_ins 0.2 --rot_ins_double 0.2 --ortho_steps 0,1 --src_steps 0,1,2,3 --sem_double 0,1,2,3,4"
  "all|infer_flux2_rotate.py|4B_ROT_anchor_all_rest2|$IDS_all|--use_masks --free_latent --free_context --ortho_local_tau 2.0 --bg_margin 1.0 --sem_ref target --strict_masks --rot_ctc 0.9 --rot_src 0.25 --rot_bg 0.35 --rot_ins 0.2 --rot_ins_double 0.2 --rot_ins_global --ortho_steps 0,1 --src_steps 0,1,2,3 --sem_double 0,1,2,3,4"
  "nocentre|infer_flux2_rotate.py|4B_ROT_nocentre_rest|$IDS_nocentre|--use_masks --free_latent --free_context --ortho_local_tau 2.0 --bg_margin 1.0 --sem_ref target --strict_masks --rot_ctc 0.9 --rot_src 0.25 --rot_bg 0.35 --rot_ins 0.2 --rot_ins_double 0.2 --rot_no_centre --ortho_steps 0,1 --src_steps 0,1,2,3 --sem_double 0,1,2,3,4"
  "rot15|infer_flux2_rotate.py|4B_ROT_ins_15_rest|$IDS_rot_add|--use_masks --free_latent --free_context --sem_ref target --strict_masks --rot_ctc 0.0 --rot_src 0.0 --rot_bg 0.0 --rot_ins 0.15 --rot_ins_double 0.15 --sem_double 0,1,2,3,4"
  "rot30|infer_flux2_rotate.py|4B_ROT_ins_30_rest|$IDS_rot_add|--use_masks --free_latent --free_context --sem_ref target --strict_masks --rot_ctc 0.0 --rot_src 0.0 --rot_bg 0.0 --rot_ins 0.3 --rot_ins_double 0.3 --sem_double 0,1,2,3,4"
  "add44|infer_flux2_shift.py|4B_ADD_ins_a44.64_rest|$IDS_rot_add|--use_masks --free_latent --free_context --sem_ref target --strict_masks --sem_double 0,1,2,3,4 --add_ins 44.64 --add_ins_double 44.64"
  "add123|infer_flux2_shift.py|4B_ADD_ins_a122.9_rest|$IDS_rot_add|--use_masks --free_latent --free_context --sem_ref target --strict_masks --sem_double 0,1,2,3,4 --add_ins 122.9 --add_ins_double 122.9"
)

WANT=("$@")
FAILED=()
for spec in "${RUNS[@]}"; do
  IFS='|' read -r name script exp ids flags <<< "$spec"
  if [ ${#WANT[@]} -gt 0 ] && [[ ! " ${WANT[*]} " =~ " ${name} " ]]; then continue; fi
  IFS=',' read -r -a all_ids <<< "$ids"
  n=${#GPU_LIST[@]}
  echo "== $(date '+%F %T') ${name}: ${#all_ids[@]} images -> results_micebench/mice_flux2_klein_steer_${exp}"
  pids=()
  for k in "${!GPU_LIST[@]}"; do
    part=()
    for j in "${!all_ids[@]}"; do (( j % n == k )) && part+=("${all_ids[$j]}"); done
    [ ${#part[@]} -eq 0 ] && continue
    part_csv=$(IFS=','; echo "${part[*]}")
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPU_LIST[$k]}" python "$script" $flags \
      --pretrained_model_name_or_path "$MODEL" --dataset_root "$DATA" \
      --exp_name "$exp" --sample_ids "$part_csv" > "logs/full_${name}_gpu${GPU_LIST[$k]}.log" 2>&1 &
    pids+=($!)
    sleep 20   # let the first process write args.json before the next one checks it
  done
  ok=1
  for p in "${pids[@]}"; do wait "$p" || ok=0; done
  done_n=0
  for i in "${all_ids[@]}"; do [ -f "results_micebench/mice_flux2_klein_steer_${exp}/${i}_result.png" ] && done_n=$((done_n + 1)); done
  echo "   ${name}: ${done_n}/${#all_ids[@]} done"
  if [ $ok -eq 0 ] || [ $done_n -ne ${#all_ids[@]} ]; then FAILED+=("$name"); echo "   see logs/full_${name}_gpu*.log"; fi
done
echo "== $(date '+%F %T') finished; incomplete: ${FAILED[*]:-none}"
