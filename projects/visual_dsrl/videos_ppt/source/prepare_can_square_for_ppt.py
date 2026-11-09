"""Audit the completed visual trajectories and prepare exact slide assets."""
import json
from pathlib import Path
import subprocess
from PIL import ImageFont

ROOT = Path('/home/yrz/visual_dsrl_na/videos_ppt')
SHARE = ROOT / 'share'
SHARE.mkdir(exist_ok=True)
for task in ['can', 'square']:
    completed = json.loads((ROOT / 'results' / task / 'COMPLETED.json').read_text())
    assert completed['state'] == 'complete' and completed['num_rollouts'] == 10
    assert len({r['initial_state_sha256'] for r in completed['rollouts']}) == 10
    assert all(r['atomic_steps'] == 300 and r['dp_decodes'] == 75 and not r['smoke_only']
               and r['one_decode_and_physical_forwarding_verified']
               for r in completed['rollouts'])
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    label = '%s | Visual DP+DSRL | Rollout 10/10 | SUCCESS' % task.title()
    bbox = font.getbbox(label)
    print('AUDIT', task, 'successes', completed['successes'], 'unique_initial_states', 10,
          'label_pixels', bbox[2] - bbox[0], flush=True)
    assert bbox[2] - bbox[0] < 505, 'Label exceeds frame width'
    source = completed['combined']['path']
    output = SHARE / (task + '_visual_10rollouts_slide.mp4')
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', source,
                    '-vf', 'scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2:color=white',
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '25',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(output)], check=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-ss', '00:00:10',
                    '-i', str(output), '-frames:v', '1', str(SHARE / (task + '_visual_10rollouts_poster.png'))], check=True)
    (SHARE / (task + '_visual_COMPLETED.json')).write_text(json.dumps(completed, indent=2))
    subprocess.run(['sha256sum', str(output), str(SHARE / (task + '_visual_10rollouts_poster.png'))], check=True)
