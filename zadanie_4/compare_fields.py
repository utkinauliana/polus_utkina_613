from __future__ import print_function
import csv
import glob
import math
import sys

def load(prefix):
    files=sorted(glob.glob(prefix+".rank*.csv"))
    if not files:
        raise ValueError("No matching files: "+prefix)
    result={}
    for path in files:
        with open(path) as f:
            for row in csv.DictReader(f):
                key=(int(row["i"]),int(row["j"]))
                if key in result:
                    raise ValueError("Duplicate point: %r" % (key,))
                v=float(row["w"])
                if math.isnan(v) or math.isinf(v):
                    raise ValueError("Nonfinite grid value")
                result[key]=v
    return result

if len(sys.argv)!=3:
    sys.exit("Usage: python compare_fields.py reference_prefix test_prefix")
a=load(sys.argv[1]);b=load(sys.argv[2])
if set(a)!=set(b):
    sys.exit("Different sets of grid points")
if not a:
    sys.exit("Empty grids")
maxabs=max(abs(a[k]-b[k]) for k in a)
rel=math.sqrt(sum((a[k]-b[k])**2 for k in a)/max(sum(x*x for x in a.values()),1e-300))
print("points=%d max_abs_error=%.14g relative_l2_error=%.14g" % (len(a),maxabs,rel))
ok=maxabs<=1e-8 and rel<=1e-8
print("field_check=%s" % ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
