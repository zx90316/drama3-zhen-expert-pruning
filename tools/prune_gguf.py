"""Physically remove routed experts from an audio.cpp fish_drama3 GGUF.

usage: prune_gguf.py <in.gguf> <keep.json> <out.gguf>
keep.json: {"keep": [[expert ids kept in layer 0], [layer 1], ...]}  (ascending ids; 40 layers)

Expert banks [E, rows, cols] keep the selected rows of their leading dimension (each expert is a
contiguous byte range, whatever its quantization). The router mlp.gate.weight [E, hidden] keeps
the matching rows. The embedded config.json gains text_config.num_experts_per_layer, which the
loader reads. Every other tensor, KV and embedded file is copied unchanged.
"""
import json, re, sys
import numpy as np
import gguf

src, keep_path, dst = sys.argv[1:4]
keep = json.load(open(keep_path, encoding="utf8"))["keep"]
r = gguf.GGUFReader(src)
f = r.fields

def sval(name):
    fld = f[name]
    return bytes(fld.parts[fld.data[0]]).decode("utf8")

def arr(name):
    fld = f[name]
    return [fld.parts[i] for i in fld.data]

# --- embedded files (config.json gets per-layer expert counts)
names = [bytes(p).decode("utf8") for p in arr("audiocpp.embedded_files.names")]
offsets = [int(p[0]) for p in arr("audiocpp.embedded_files.offsets")]
blob_field = f["audiocpp.embedded_files.data"]
blob = np.concatenate([blob_field.parts[i] for i in blob_field.data]).astype(np.uint8).tobytes()
assert len(blob) == offsets[-1], (len(blob), offsets[-1])
files = {n: blob[offsets[i]:offsets[i + 1]] for i, n in enumerate(names)}
cfg = json.loads(files["config.json"])
tc = cfg["text_config"]
L = tc["num_hidden_layers"]
assert len(keep) == L, f"keep.json needs {L} layers"
tc["num_experts_per_layer"] = [len(k) for k in keep]
tc["num_experts"] = max(len(k) for k in keep)
cfg.setdefault("pruning", {})["keep_counts"] = tc["num_experts_per_layer"]
files["config.json"] = json.dumps(cfg, ensure_ascii=False, indent=2).encode("utf8")
new_offsets = [0]
for n in names:
    new_offsets.append(new_offsets[-1] + len(files[n]))
new_blob = b"".join(files[n] for n in names)

# --- tensors
exp_re = re.compile(r"model_weights/model\.language_model\.layers\.(\d+)\.mlp\.(experts\.(gate|up|down)_proj\.weight|gate\.weight)$")
tnames = [bytes(p).decode("utf8") for p in arr("audiocpp.tensor_names")]
ranks = [int(p[0]) for p in arr("audiocpp.tensor_ranks")]
shapes_flat = [int(p[0]) for p in arr("audiocpp.tensor_shapes")]
shapes, pos = [], 0
for rk in ranks:
    shapes.append(shapes_flat[pos:pos + rk]); pos += rk
logical = dict(zip(tnames, shapes))

w = gguf.GGUFWriter(dst, arch=sval("general.architecture"), use_temp_file=False)
skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture",
        "audiocpp.embedded_files.data", "audiocpp.embedded_files.offsets", "audiocpp.tensor_shapes"}
for k, fld in f.items():
    if k in skip:
        continue
    t = fld.types
    if t[0] == gguf.GGUFValueType.STRING:
        w.add_string(k, sval(k))
    elif t[0] == gguf.GGUFValueType.ARRAY and t[-1] == gguf.GGUFValueType.STRING:
        w.add_array(k, [bytes(p).decode("utf8") for p in arr(k)])
    elif t[0] == gguf.GGUFValueType.ARRAY:
        w.add_key_value(k, [p[0].item() for p in arr(k)], gguf.GGUFValueType.ARRAY, t[-1])
    else:
        w.add_key_value(k, fld.parts[fld.data[0]][0].item(), t[0])

plan = []
for idx, t in enumerate(r.tensors):
    name = tnames[idx]
    assert t.name == name or t.name == f"_audiocpp.{idx}", (idx, t.name, name)
    m = exp_re.match(name)
    shape = list(shapes[idx])
    data = t.data
    ids = None
    if m:
        ids = keep[int(m.group(1))]
        assert data.shape[0] == shape[0], (name, data.shape, shape)
        shape[0] = len(ids)
    plan.append((t, ids, shape))
w.add_key_value("audiocpp.tensor_shapes", [d for _, _, s in plan for d in s], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT64)
w.add_key_value("audiocpp.embedded_files.offsets", new_offsets, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
w.add_key_value("audiocpp.embedded_files.data", new_blob, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT8)
for t, ids, _ in plan:
    d = t.data
    np_shape = list(d.shape)
    nbytes = d.nbytes
    if ids is not None:
        nbytes = nbytes // np_shape[0] * len(ids)
        np_shape[0] = len(ids)
    w.add_tensor_info(t.name, np_shape, d.dtype, nbytes, raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for k, (t, ids, _) in enumerate(plan):
    w.write_tensor_data(np.ascontiguousarray(t.data[ids] if ids is not None else t.data))
    if ids is not None and tnames[k].endswith("down_proj.weight"):
        print("layer", tnames[k].split(".")[3], len(ids), flush=True)
w.close()
print(json.dumps({"out": dst, "experts_per_layer": tc["num_experts_per_layer"], "total_experts": sum(tc["num_experts_per_layer"])}))
