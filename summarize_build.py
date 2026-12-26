"""One row per compiled model: binary size, and OCM use per tile if the compiler wrote
compiler_dir/*_perfProfilingInfo.json (as in MarvellMLTools/compiler_dir). usage: summarize_build.py build"""
import sys, os, glob, json, re
root = sys.argv[1] if len(sys.argv) > 1 else "build"
print("name,model,prec,tiles,batch,bin_bytes,wb_ocm_per_tile,peak_ocm_per_tile,peak_ocm_pct,layers")
for d in sorted(glob.glob(os.path.join(root, "*", ""))):
    n = os.path.basename(d.rstrip("/")); m = re.match(r"(.+)_(fp16|int8)_t(\d+)_b(\d+)$", n)
    if not m: continue
    b = os.path.join(d, n + ".bin"); size = os.path.getsize(b) if os.path.exists(b) else ""
    w = pk = pct = nl = ""
    for f in glob.glob(os.path.join(d, "**", "*perfProfilingInfo.json"), recursive=True):
        j = json.load(open(f)); o = j.get("ocm_stats", {})
        w, pk, pct = o.get("total_weights_biases_ocm_usage_per_tile_bytes", ""), o.get("peak_ocm_usage_per_tile_bytes", ""), o.get("peak_ocm_percentage_used_per_tile", "")
        nl = len(j.get("layers", [])); break
    print(",".join(map(str, [n, m[1], m[2], int(m[3]), int(m[4]), size, w, pk, pct, nl])))
