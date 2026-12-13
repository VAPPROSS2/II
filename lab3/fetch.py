from pathlib import Path
import requests, hashlib, time
root = Path(__file__).parent / 'data'
root.mkdir(exist_ok=True)
base = 'https://huggingface.co/distilbert/distilgpt2/resolve/main/'
source = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
for name in 'input.txt config.json tokenizer.json tokenizer_config.json merges.txt vocab.json model.safetensors'.split():
    target = root/name
    if target.exists(): continue
    for attempt in range(4):
        try:
            with requests.get(source if name=='input.txt' else base+name, stream=True,timeout=60) as response:
                response.raise_for_status()
                with (root/'download.tmp').open('wb') as f:
                    for part in response.iter_content(262144): f.write(part)
            if name=='model.safetensors':
                meta=requests.get('https://huggingface.co/api/models/distilbert/distilgpt2?blobs=true',timeout=30).json()
                sha=next(x['lfs']['sha256'] for x in meta['siblings'] if x['rfilename']==name)
                with (root/'download.tmp').open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==sha
            (root/'download.tmp').replace(target)
            print(name,target.stat().st_size)
            break
        except Exception as e:
            print(type(e).__name__,name)
            if attempt==3: raise
            time.sleep(3)
