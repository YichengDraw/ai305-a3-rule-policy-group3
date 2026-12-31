# Run from website/fast after building the unmodified version once.
# INPUT is the original MuJoCo 3.17.0 Wasm binary. INC is the matching include folder.
from pathlib import Path
import subprocess as sp,os,re
Path('build').mkdir(exist_ok=True)
sp.run(['wasm2wat','--no-debug-names',os.environ['INPUT'],'-o','build/base.wat'],check=True)
sp.run(['zig','cc','-O3','-ffp-contract=off','-msimd128','-mbulk-memory','-target','wasm32-wasi','-I'+os.environ['INC'],'-c','proj.c','-o','build/proj.o'],check=True)
sp.run(['zig','wasm-ld','--no-entry','--allow-undefined','--import-memory','build/proj.o','-o','build/proj.wasm'],check=True)
sp.run(['wasm2wat','--no-debug-names','build/proj.wasm','-o','build/proj.wat'],check=True)
w=Path('build/proj.wat').read_text()
assert w.count('\n  (func ')==1 and '(data ' not in w
imports=dict(re.findall(r'\(import "env" "(\w+)" \(func \(;(\d+);',w))
symbols=sp.check_output(['wasm-objdump','-x',os.environ['INPUT']],text=True)
symbols=dict((s,i) for i,s in re.findall(r'func\[(\d+)\] sig=\d+ <(\w+)>',symbols))
ids={v:symbols[k] for k,v in imports.items()}
f=w[w.index('  (func (;'):w.index('\n  (global ')].replace('(;8;) (type 3)',' $a3_project (type 0)')
f=f.split("\n  (table ")[0]
f=re.sub(r'call (\d+)',lambda m:'call '+ids[m[1]],f)
base=Path('build/base.wat').read_text()
assert base.count('call 5441\n')==2
base=base.replace('call 5441\n','call $a3_project\n')
i=base.index('\n  (table (;')
Path('build/fast.wat').write_text(base[:i]+'\n'+f+base[i:])
sp.run(['wat2wasm','build/fast.wat','-o','build/project.wasm'],check=True)

sp.run(['wasm-opt','--all-features','-O3','--strip-debug','build/project.wasm','-o','mujoco.wasm'],check=True)
