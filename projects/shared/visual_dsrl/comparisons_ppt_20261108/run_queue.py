import subprocess
from pathlib import Path
r=Path('/home/yrz/visual_dsrl_na/comparisons_ppt_20261108')
for task in ['can','square']:
 with open(r/(task+'.log'),'ab',buffering=0) as log:
  subprocess.run(['/home/yrz/Transport/work/envs/dsrl39/bin/python','-u','/home/yrz/visual_dsrl_na/videos_ppt/source/render_can_square_pairs.py','--task',task],stdout=log,stderr=log,check=True)
