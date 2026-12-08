#!/usr/bin/env python3
"""One-time local audio setup. Downloads public weights; never sends audio to a model API."""
from pathlib import Path
import subprocess
import sys
import venv
root=Path.home()/'Library/Application Support/Charlie/local-audio'
venv.EnvBuilder(with_pip=True).create(root/'.venv')
python=root/'.venv/bin/python'
subprocess.run([str(python),'-m','pip','install','-r',str(Path(__file__).resolve().parents[1]/'requirements-local-audio.txt')],check=True)
code="""from huggingface_hub import snapshot_download
from pathlib import Path
import json
root=Path.home()/'Library/Application Support/Charlie/local-audio'
path=snapshot_download('mlx-community/whisper-large-v3-mlx',local_dir=str(root/'model-large-v3'),allow_patterns=['*.json','*.safetensors','*.npz'],token=False)
(root/'model-config.json').write_text(json.dumps({'repository':'mlx-community/whisper-large-v3-mlx','path':path,'runtime':'mlx-whisper 0.4.3','inference':'local-only'}))
"""
subprocess.run([str(python),'-c',code],check=True)
print('Local transcription ready. Runtime inference is offline; no paid fallback.')
