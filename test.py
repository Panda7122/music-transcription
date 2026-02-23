#!/usr/bin/env python3
import numpy as np
import sys

path = "./expect_prob_table/X7PQQivDNt.npy"
try:
    arr = np.load(path, mmap_mode='r')
except Exception as e:
    print(f"Error loading {path}: {e}", file=sys.stderr)
    sys.exit(1)
onset = arr[:, 0]

print(np.count_nonzero(onset))