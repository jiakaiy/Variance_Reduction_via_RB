#!/usr/bin/env bash
set -u
ACCOUNT=${ACCOUNT:-cse595f26_class}
OUT=${OUT:-resource_check_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
# Queries only; no allocation and no submission.
sacctmgr -nP show assoc where user="$USER" account="$ACCOUNT" format=User,Account,Partition,QOS,MaxJobs,MaxSubmit,GrpTRES,MaxTRES >"$OUT/association.txt" 2>"$OUT/association.err" || true
sinfo -o '%P %G %l %D %a' >"$OUT/partitions.txt" 2>"$OUT/partitions.err" || true
squeue -u "$USER" -o '%.18i %.12P %.30j %.8T %.10M %.20R' >"$OUT/jobs.txt" 2>"$OUT/jobs.err" || true
printf 'Account=%s\nUser=%s\nThese are queries, not proof of entitlement. Review errors.\n' "$ACCOUNT" "$USER" >"$OUT/README.txt"
echo "$OUT"
