#!/bin/bash
shopt -s nullglob
for f in result/output_*.pt; do
  id=$(sed -n "s|.*/output_('\([^']*\)',)\.pt$|\1|p" <<< "$f")
  if [ -n "$id" ]; then
    new="result/output_${id}.pt"
    mv -v -- "$f" "$new"
  fi
done