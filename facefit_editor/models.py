"""Download official dependency assets directly from Hugging Face into a local cache; verify SHA-256."""
from pathlib import Path
import argparse,hashlib,shutil
ASSETS=(
 ('google/gnm-v4','v4_0/gnm_head.npz','gnm_head.npz','89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44'),
 ('google/gmr-v4','v4_0/tflite/gmr_head/metadata.json','metadata.json','2f5a27643cbf29a6d534668f2228aa8b86e2d701e61c9c78d19225025dad15e8'),
 ('google/gmr-v4','v4_0/tflite/gmr_head/model.tflite','model.tflite','6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877'),
 ('google/glr-v4','v4_0/tflite/glr_head_small/metadata.json','glr/metadata.json','6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2'),
 ('google/glr-v4','v4_0/tflite/glr_head_small/model.tflite','glr/model.tflite','3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--models',type=Path,required=True);a=cli.parse_args()
    for repo,remote,local,digest in ASSETS:
        p=a.models/local
        if p.is_file():
            if sha(p)!=digest:raise ValueError(f'Unexpected checksum for existing {local}; use a fresh model directory.')
            print('verified',local,flush=True);continue
        from huggingface_hub import hf_hub_download
        source=Path(hf_hub_download(repo_id=repo,filename=remote))
        if sha(source)!=digest:raise ValueError(f'Official asset checksum changed: {remote}; do not silently substitute')
        p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,p);print('downloaded',local,flush=True)
if __name__=='__main__':main()
