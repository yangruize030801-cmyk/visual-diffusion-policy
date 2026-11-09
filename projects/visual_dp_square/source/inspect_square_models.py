import hashlib
from pathlib import Path

import h5py


DATASET = Path("/home/yrz/square_visual_dp_dsrl/data/raw/demo_v141.hdf5")


with h5py.File(DATASET, "r") as handle:
    data = handle["data"]
    hashes = []
    for demo_name in data:
        model_file = data[demo_name].attrs["model_file"]
        if isinstance(model_file, str):
            model_file = model_file.encode("utf-8")
        hashes.append(hashlib.sha256(model_file).hexdigest())

print(f"DEMOS={len(hashes)}")
print(f"UNIQUE_MODEL_XML_SHA256={len(set(hashes))}")
print(f"FIRST_MODEL_XML_SHA256={hashes[0]}")
