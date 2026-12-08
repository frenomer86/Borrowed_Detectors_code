#!/bin/sh
# Download every raw file used by the study and verify it against the SHA-256 digests recorded in
# data/MANIFEST.json.  Files are placed in RAW: the first argument, else $VANE_RAW, else <repository>/data_raw,
# which is also where src/vane_data.py looks (set VANE_RAW for both when the files live elsewhere).
# usage: sh scripts/download_data.sh [RAW_DIR]
set -e
REPO=$(cd "${VANE_ROOT:-$(dirname "$0")/..}" && pwd)
RAW=${1:-${VANE_RAW:-$REPO/data_raw}}
HF=https://huggingface.co/datasets
UCI=https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease
mkdir -p "$RAW/h"
get() {  # get URL DEST : skip when the file already exists
  if [ ! -s "$2" ]; then echo "fetch $2"; curl -fsSL --retry 3 -o "$2" "$1"; fi
}
# Tier R and the coarse ToN-IoT member: NetFlow-v3 (University of Queensland, Hugging Face mirror)
get $HF/keys-i/netFlow/resolve/main/data/NF-UNSW-NB15-v3.parquet   "$RAW/nf_unsw_v3.parquet"
get $HF/keys-i/netFlow/resolve/main/data/NF-BoT-IoT-v3.parquet     "$RAW/NF-BoT-IoT-v3.parquet"
get $HF/keys-i/netFlow/resolve/main/data/NF-ToN-IoT-v3.parquet     "$RAW/NF-ToN-IoT-v3.parquet"
get $HF/keys-i/netFlow/resolve/main/data/NF-CICIDS2018-v3.parquet  "$RAW/NF-CICIDS2018-v3.parquet"
get $HF/keys-i/netFlow/resolve/main/metadata/NetFlow_v3_Features.csv "$RAW/NetFlow_v3_Features.csv"
# Tier H: NSL-KDD (KDDTrain+ and KDDTest+ from the archive), UNSW-NB15 partitions, CIC-IDS2017
get $HF/Mireu-Lab/NSL-KDD/resolve/main/train.csv            "$RAW/h/nsl_train.csv"
get $HF/Mireu-Lab/NSL-KDD/resolve/main/test.csv             "$RAW/h/nsl_test.csv"
get $HF/Mireu-Lab/NSL-KDD/resolve/main/Archives/KDD.zip     "$RAW/h/nsl_archive.zip"
if [ ! -s "$RAW/h/KDD/KDDTrain+.txt" ]; then (cd "$RAW/h" && unzip -o -q nsl_archive.zip); fi
get $HF/Mireu-Lab/UNSW-NB15/resolve/main/train.csv          "$RAW/h/unsw_train.csv"
get $HF/Mireu-Lab/UNSW-NB15/resolve/main/test.csv           "$RAW/h/unsw_test.csv"
for f in Friday-WorkingHours-Afternoon-DDos Friday-WorkingHours-Afternoon-PortScan Friday-WorkingHours-Morning \
         Monday-WorkingHours Thursday-WorkingHours-Afternoon-Infilteration Thursday-WorkingHours-Morning-WebAttacks \
         Tuesday-WorkingHours Wednesday-workingHours; do
  get "$HF/c01dsnap/CIC-IDS2017/resolve/main/$f.pcap_ISCX.csv" "$RAW/h/cic17_$f.csv"
done
# Cross-domain check: UCI heart disease, four hospitals
for s in cleveland hungarian switzerland va; do get "$UCI/processed.$s.data" "$RAW/h/heart_$s.data"; done
# Verify SHA-256 against the manifest
python3 - "$RAW" "$REPO/data/MANIFEST.json" << 'PY'
import hashlib, json, os, sys
raw = sys.argv[1]
man = json.load(open(sys.argv[2]))
bad = 0
for rel, info in sorted(man["raw_files"].items()):
    p = os.path.join(raw, rel)
    if not os.path.exists(p):
        print("MISSING", rel); bad += 1; continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    ok = h.hexdigest() == info["sha256"]
    bad += not ok
    print("OK      " if ok else "MISMATCH", rel)
print(f"{len(man['raw_files']) - bad} of {len(man['raw_files'])} files verified")
sys.exit(1 if bad else 0)
PY
