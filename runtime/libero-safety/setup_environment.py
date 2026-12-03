from pathlib import Path
import subprocess
import json
import os

ROOT = Path('/data20t/embodied/why/aspire')
HERE = ROOT / 'runtime/libero-safety'
VENV = ROOT / 'envs/libero-safety'
REPO = ROOT / 'LIBERO-Safety'
def run(args, **kwargs):
    subprocess.run([str(a) for a in args], check=True, **kwargs)

run([ROOT / 'tools/uv/uv', 'venv', '--python', ROOT / 'tools/python/cpython-3.11.18-linux-x86_64-gnu/bin/python3.11', VENV])
site = VENV / 'lib/python3.11/site-packages'
(site / 'shared_simulation_dependencies.pth').write_text(str(ROOT / 'ASPIRE/.venv-libero/lib/python3.11/site-packages') + '\n')
env = os.environ.copy()
env['UV_CACHE_DIR'] = str(ROOT / 'cache/uv')
run([ROOT / 'tools/uv/uv', 'pip', 'install', '--python', VENV / 'bin/python', '--no-deps',
     'wand==0.6.13', 'scikit-image==0.22.0', 'tifffile==2024.9.20', 'lazy-loader==0.4'], env=env)
libraries = ROOT / 'system_libraries'
libraries.mkdir(exist_ok=True)
run(['apt-get', 'download', 'libmagickwand-6.q16-6', 'libmagickcore-6.q16-6', 'imagemagick-6-common',
     'liblqr-1-0', 'libfftw3-double3'], cwd=libraries)
for package in libraries.glob('*.deb'):
    run(['dpkg-deb', '-x', package, libraries / 'extracted'])
lib = libraries / 'extracted/usr/lib'
for name in ['MagickWand', 'MagickCore']:
    path = lib / ('lib' + name + '-6.Q16.so.6')
    if not path.exists():
        path.symlink_to(Path('x86_64-linux-gnu') / path.name)
(HERE / 'environment_setup_status.json').write_text(json.dumps({'status': 'prepared', 'venv': str(VENV),
 'dependency_reuse': 'Read-only existing simulation packages via .pth; Safety/robosuite and cap_harness selected explicitly with PYTHONPATH',
 'system_packages_installed_globally': False}, indent=2))
