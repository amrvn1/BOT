# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for MT5AIBot.
Includes CustomTkinter visual assets, scikit-learn, and matplotlib hooks.
"""

import sys
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# Collect CustomTkinter assets
customtkinter_datas = collect_data_files('customtkinter')

hidden_imports = [
    'customtkinter',
    'darkdetect',
    'packaging',
    'pystray',
    'PIL',
    'matplotlib',
    'matplotlib.backends.backend_tkagg',
    'sklearn',
    'sklearn.ensemble',
    'sklearn.metrics',
    'pandas',
    'numpy',
    'joblib',
    'sqlite3',
    'MetaTrader5',
    'requests',
    'websocket',
    'deriv_engine',
]
# Collect sklearn submodules, but skip the optional array-API shims that import torch/jax/cupy.
# Those libraries aren't installed and the bot doesn't use them, so importing them only
# produces "No module named 'torch'" warnings during the build.
_UNUSED_LIBS = ('torch', 'jax', 'cupy', 'dask', 'tensorflow')
hidden_imports += collect_submodules(
    'sklearn',
    filter=lambda name: not any(f'.{lib}' in name or name.endswith(lib) for lib in _UNUSED_LIBS),
)

a = Analysis(
    ['MT5AIBot.py'],
    pathex=['.'],
    binaries=[],
    datas=customtkinter_datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'jax', 'cupy', 'dask', 'tensorflow', 'IPython', 'pytest'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='MT5AIBot',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='MT5AIBot_App',
)
