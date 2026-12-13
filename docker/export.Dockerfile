FROM nvcr.io/nvidia/pytorch:23.08-py3

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir onnx onnxruntime "numpy<2" spconv-cu120 \
    && git clone --depth 1 https://github.com/open-mmlab/OpenPCDet.git /opt/OpenPCDet \
    && cd /opt/OpenPCDet && pip install --no-cache-dir -r requirements.txt

RUN python3 - <<'PY'
import pathlib, re
targets = [
    "/opt/OpenPCDet/pcdet/datasets/__init__.py",
]
for f in targets:
    p = pathlib.Path(f)
    out = []
    for line in p.read_text().splitlines():
        m = re.match(r'^(\s*)from \.\S+ import (.+)$', line)
        if m and '(' not in line:  # skip multi-line parenthesised imports
            indent, names = m.group(1), m.group(2)
            parsed = [n.split(' as ')[-1].strip() for n in names.split(',')]
            out.append(f"{indent}try:")
            out.append(f"{indent}    {line.strip()}")
            out.append(f"{indent}except Exception:")
            out.append(f"{indent}    " + "; ".join(f"{n} = None" for n in parsed))
        else:
            out.append(line)
    p.write_text("\n".join(out) + "\n")
    print("patched", f)

pathlib.Path("/opt/OpenPCDet/pcdet/version.py").write_text("__version__ = '0.0.0+nexus'\n")
print("stubbed pcdet/version.py")

pathlib.Path("/usr/lib/python3.10/sitecustomize.py").write_text(
    "import sys, types\n"
    "\n"
    "class _PcdetCudaStub:\n"
    "    def find_module(self, fullname, path=None):\n"
    "        if 'pcdet.ops' in fullname and ('_cuda' in fullname or '_ext' in fullname):\n"
    "            return self\n"
    "    def load_module(self, fullname):\n"
    "        if fullname in sys.modules:\n"
    "            return sys.modules[fullname]\n"
    "        mod = types.ModuleType(fullname)\n"
    "        mod.__package__ = fullname.rsplit('.', 1)[0]\n"
    "        sys.modules[fullname] = mod\n"
    "        return mod\n"
    "\n"
    "sys.meta_path.insert(0, _PcdetCudaStub())\n"
)
print("installed CUDA op stub finder via sitecustomize.py")
PY

ENV PYTHONPATH=/workspace:/opt/OpenPCDet
ENTRYPOINT ["python", "-m", "scripts.export_pointpillars"]
