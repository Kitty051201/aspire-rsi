import subprocess,sys
gpu_ids=[int(value) for value in sys.argv[1].split(',')]
minimum=int(sys.argv[2])
lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
available={int(line.split(',')[0]):int(line.split(',')[1]) for line in lines}
for gpu in gpu_ids:
 if available.get(gpu,0)<minimum:raise SystemExit(f'GPU {gpu} has {available.get(gpu,0)} MiB free; need at least {minimum}. Select other GPUs or wait.')
print('Selected physical GPUs:',gpu_ids,'free MiB:',{gpu:available[gpu] for gpu in gpu_ids})
