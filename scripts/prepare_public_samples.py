"""Generate procedural stand-ins for running the public demo; not evaluation data."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    config = json.loads((ROOT / 'configs/samples.json').read_text())
    for index, (name, entry) in enumerate(config.items()):
        path = ROOT / entry['path']
        if path.exists():
            print(f'Keeping existing {name}')
            continue
        h, w = entry['height'], entry['width']
        y, x = np.mgrid[:h, :w]
        x = x / max(w-1, 1); y = y / max(h-1, 1)
        field = 35 + 130*x + 35*np.sin((index+2)*np.pi*y)
        field += 25*((np.floor(x*12)+np.floor(y*12)) % 2)
        circle = (x-.52)**2 + (y-.48)**2 < .12**2
        field[circle] = 220
        path.parent.mkdir(parents=True, exist_ok=True)
        np.uint8(np.clip(np.rint(field),0,255)).tofile(path)
        print(f'Generated procedural stand-in: {name} ({w}x{h})')
    print('These are NOT the coursework images and do NOT reproduce published scores.')

if __name__ == '__main__':
    main()
