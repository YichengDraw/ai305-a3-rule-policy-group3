"""Keep the pinned SciPy least-squares stack; omit optional packages and examples.
Each retained entry is the upstream file. The wheel index lists just those entries.
"""
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

TRIM = ('scipy', 'opencv-python')
OMIT = tuple('scipy/'+s+'/' for s in (
    'cluster', 'datasets', 'fftpack', 'integrate', 'interpolate', 'io', 'misc',
    'ndimage', 'odr', 'signal', 'stats'))


def keep(name):
    if 'LICENSE' in name or 'NOTICE' in name:
        return True
    return not (name.startswith(OMIT) or (name.startswith('cv2/data/') and name.endswith('.xml')))


def trim(dest):
    index = dest / "pyodide-lock.json"
    lock = json.loads(index.read_text())
    for key in TRIM:
        package = lock["packages"][key]
        path = dest / package["file_name"]
        target = path.with_suffix('.tmp')
        with ZipFile(path) as src, ZipFile(target, 'w', ZIP_DEFLATED, compresslevel=9) as out:
            for entry in src.infolist():
                name = entry.filename
                if not keep(name):
                    continue
                content = src.read(name)
                if name.endswith('.dist-info/RECORD'):
                    content = b''.join(line for line in content.splitlines(True)
                                       if keep(line.split(b',',1)[0].decode()))
                out.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)
        target.replace(path)
        package['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    index.write_text(json.dumps(lock, separators=(',', ':')),encoding='utf-8')


def inventory(path):
    # Fingerprint uncompressed entries so zlib versions can differ on Mac and Linux.
    h = hashlib.sha256()
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            h.update(name.encode()+b'\x00'+hashlib.sha256(z.read(name)).digest())
    return h.hexdigest()
