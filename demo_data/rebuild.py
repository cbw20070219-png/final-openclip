"""Restore the ten images, cases and independent teacher reference from data.csv."""
import argparse
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Output demo_data directory')
    parser.add_argument('--source-root', type=Path, help='Copy restored dataset images instead of downloading')
    args = parser.parse_args()
    with (ROOT / 'data.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    gallery = []
    for row in rows:
        image_path = 'images/' + Path(row['image_path']).name
        target = args.root / image_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            local = args.source_root / row['image_path'] if args.source_root else None
            if local is not None and local.exists():
                shutil.copy2(local, target)
            else:
                with urlopen(row['image_url']) as response:
                    payload = response.read()
                with Image.open(io.BytesIO(payload)) as image:
                    image = image.convert('RGB')
                    image.thumbnail((512, 512))
                    output = io.BytesIO()
                    image.save(output, format='JPEG', quality=88)
                target.write_bytes(output.getvalue())
        assert hashlib.sha256(target.read_bytes()).hexdigest() == row['image_sha256'], str(target)
        caption = ' '.join(html.unescape(row['caption']).split())
        headline = ' '.join(html.unescape(row['headline']).split())
        gallery.append(dict(article_id=row['article_id'], image=image_path, caption=caption, headline=headline,
                            text=(caption + ' ' + headline).strip(), url=row['url'], image_url=row['image_url']))
    cases = []
    for index in range(10):
        direction = 'text_to_image' if index < 5 else 'image_to_text'
        prefix = 'T2I-' if index < 5 else 'I2T-'
        cases.append(dict(case_id=prefix + f'{index % 5 + 1:02}', direction=direction,
                          query_index=index, expected_article_id=gallery[index]['article_id']))
    demo = dict(description='Ten curated fine-tuned OpenCLIP pairs, not a dataset accuracy estimate',
                gallery=gallery, cases=cases, candidates=10)
    (args.root / 'cases.json').write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding='utf-8')
    # Independent reference is copied from teacher; never use student output as the answer.
    with np.load(PROJECT / 'openclip_teacher/runs/current/demo_reference.npz', allow_pickle=False) as data:
        np.savez(args.root / 'reference.npz', **{key: data[key] for key in data.files})
    print('Restored 10 checked images, cases.json and independent reference.npz')


if __name__ == '__main__':
    main()
