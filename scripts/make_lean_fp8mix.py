"""Strip duplicate EXL3 dense projections that model-fp8dense.safetensors replaces and 256-byte align every shard tensor.

Usage:
  python3 make_lean_fp8mix.py <src_model_dir> <dst_model_dir> [--dry]

Frees ~6.39 GiB of unified memory on DeepSeek-V4.1-Flash-1214 EXL3 + FP8-dense checkpoints
and cuts load-time memory copies from ~29 GB to ~0.3 GB on Apple Silicon.
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time

FP8 = "model-fp8dense.safetensors"
ALIGN = 256
X3_SUFFIX = re.compile(r"^(layers\.\d+\..+)\.(trellis|suh|svh|su|sv|mul1|mcg)$")


def read_header(path):
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        return n, json.loads(h.read(n))


def copy_entry(src, dst):
    if sys.platform == "darwin":
        subprocess.run(["cp", "-cR", src, dst], check=True)
    elif os.path.isdir(src):
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def rewrite_shard(src, dst, is_dropped, dry):
    n, hd = read_header(src)
    meta = hd.pop("__metadata__", None)
    keep = [(k, v) for k, v in sorted(hd.items(), key=lambda kv: kv[1]["data_offsets"][0]) if not is_dropped(k)]
    drop_bytes = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in hd.items() if is_dropped(k))

    def layout(hlen):
        data0 = 8 + hlen
        out, rel = {}, 0
        for k, v in keep:
            sz = v["data_offsets"][1] - v["data_offsets"][0]
            pad = (-(data0 + rel)) % ALIGN
            rel += pad
            out[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [rel, rel + sz]}
            rel += sz
        return out, rel

    newh, _ = layout(0)
    if meta is not None:
        newh["__metadata__"] = meta
    hjson = json.dumps(newh, separators=(",", ":")).encode()
    hlen = len(hjson) + ((-(8 + len(hjson))) % ALIGN)
    for _ in range(3):
        newh2, total = layout(hlen)
        if meta is not None:
            newh2["__metadata__"] = meta
        hjson = json.dumps(newh2, separators=(",", ":")).encode()
        need = len(hjson) + ((-(8 + len(hjson))) % ALIGN)
        if need == hlen:
            break
        hlen = need
    hjson = hjson + b" " * (hlen - len(hjson))
    assert (8 + hlen) % ALIGN == 0
    if dry:
        return drop_bytes, 8 + hlen + total, list(newh2)

    data0 = 8 + n
    with open(src, "rb") as fi, open(dst + ".part", "wb") as fo:
        fo.write(struct.pack("<Q", hlen))
        fo.write(hjson)
        pos = 0
        for k, v in keep:
            a, b = newh2[k]["data_offsets"]
            if a > pos:
                fo.write(b"\0" * (a - pos))
            fi.seek(data0 + v["data_offsets"][0])
            left = b - a
            while left:
                chunk = fi.read(min(left, 64 << 20))
                fo.write(chunk)
                left -= len(chunk)
            pos = b
        fo.flush()
        os.fsync(fo.fileno())
    os.rename(dst + ".part", dst)
    return drop_bytes, os.path.getsize(dst), [k for k, _ in keep]


def main():
    ap = argparse.ArgumentParser(description="Build lean 256-byte aligned EXL3 + FP8-dense checkpoint.")
    ap.add_argument("src", help="Source model directory containing EXL3 shards and model-fp8dense.safetensors")
    ap.add_argument("dst", help="Output lean model directory")
    ap.add_argument("--dry", action="store_true", help="Calculate savings without writing files")
    args = ap.parse_args()

    src = os.path.expanduser(args.src)
    dst = os.path.expanduser(args.dst)
    fp8_path = os.path.join(src, FP8)
    if not os.path.exists(fp8_path):
        raise SystemExit(f"Missing {fp8_path}")

    _, fp8h = read_header(fp8_path)
    release = {k[: -len(".weight")] for k in fp8h if k.endswith(".weight")}

    def is_dropped(name):
        m = X3_SUFFIX.match(name)
        if not m or ".ffn.experts." in name:
            return False
        base = m.group(1)
        rel = re.sub(r"\.attn\.wo_a\.slice\.\d+$", ".attn.wo_a", base)
        return rel in release

    if not args.dry:
        os.makedirs(dst, exist_ok=True)
    shards = sorted(f for f in os.listdir(src) if re.match(r"model-\d{5}-of-\d{5}\.safetensors$", f))
    weight_map, dropped_total, t0 = {}, 0, time.time()
    for f in shards:
        d, size, names = rewrite_shard(os.path.join(src, f), os.path.join(dst, f), is_dropped, args.dry)
        dropped_total += d
        for k in names:
            if k != "__metadata__":
                weight_map[k] = f
        print(f"{f}: dropped {d / 2**30:.3f} GiB, new {size / 2**30:.2f} GiB ({time.time() - t0:.0f}s)", flush=True)
    print(f"TOTAL dropped {dropped_total / 2**30:.2f} GiB")
    if args.dry:
        return

    for f in sorted(os.listdir(src)):
        if f in shards or f == "model.safetensors.index.json" or os.path.exists(os.path.join(dst, f)):
            continue
        copy_entry(os.path.join(src, f), os.path.join(dst, f))

    idx_p = os.path.join(src, "model.safetensors.index.json")
    idx = json.load(open(idx_p))
    wm = {k: v for k, v in idx["weight_map"].items() if v not in shards}
    wm.update(weight_map)
    idx["weight_map"] = wm
    json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
    print(f"Done in {time.time() - t0:.0f}s -> {dst}")


if __name__ == "__main__":
    main()
