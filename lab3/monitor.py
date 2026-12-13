"""Run a Python experiment in a scrolling Tk console and capture only its window."""
import os, sys, subprocess, threading, queue, tkinter as tk, ctypes
from pathlib import Path
from PIL import ImageGrab
ctypes.windll.user32.SetProcessDPIAware()
os.chdir(Path(__file__).parent)
root = tk.Tk()
root.title('Python 3.11   |   lab03.py   |   '+os.environ['COMPUTERNAME'])
area = tk.Text(root, font=('Consolas', -19), width=86, height=20, bg='#141921',
               fg='#f2f5f8', padx=15, pady=12, wrap='word')
area.pack(fill='both', expand=True)
events = queue.Queue()
run = None
def process():
    env=dict(os.environ, PYTHONIOENCODING='utf8')
    with open('train.log','w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.argv[1],'-u',*sys.argv[2:]],stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,encoding='utf8',env=env)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            events.put(line)
        events.put('Exit code '+str(proc.wait())+'\n')

def capture(name):
    root.update_idletasks()
    hwnd = ctypes.windll.user32.GetAncestor(root.winfo_id(),2)
    ImageGrab.grab(window=hwnd).save(name)

def read():
    global run
    while not events.empty():
        line=events.get()
        area.insert('end',line)
        area.see('end')
        if line.startswith('Run: run_'):
            run=Path(line.split()[1])
        if line.startswith('Exit code'):
            capture('exit.png')
            root.after(3500,root.destroy)
            return
        if line.startswith('top-p '): label='examples_'+str(len(list(run.glob('examples*.png')))+1)
        elif line.startswith('Decoder parameters'): label='setup'
        elif line.startswith('DistilGPT2 parameters'): label='transfer'
        elif line.startswith('Epoch'): label='epoch_'+str(len(list(run.glob('epoch*.png')))+1)
        elif line.startswith('Decoder top-p'): label='decoder_modes'
        elif line.startswith('DistilGPT2 top-p'): label='transfer_modes'
        elif line.startswith('ROMEO:'): label='prompt_'+str(len(list(run.glob('prompt*.png')))+1)
        else: continue
        capture((run or Path('.'))/(label+'.png'))
    root.after(100,read)
root.after(500,lambda:threading.Thread(target=process,daemon=True).start())
root.after(550,read)
root.mainloop()
