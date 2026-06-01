import json
import os
import pickle
from shapely import wkt
from tqdm import tqdm


def create_metadata_map(root_dir, output_pkl):
    samples = []
    label_map = {'no-damage': 0, 'minor-damage': 1, 'major-damage': 2, 'destroyed': 3}

    # Walk through the root directory (test or hold) searching for every
    # post-disaster .json file in any 'labels' folder
    all_json_paths = []
    for root, dirs, files in os.walk(root_dir):
        if 'labels' in root:
            for f in files:
                if f.endswith('.json'):
                    all_json_paths.append(os.path.join(root, f))

    print(f"Found {len(all_json_paths)} JSON files. Extracting buildings...")

    for json_path in tqdm(all_json_paths):
        if 'post_disaster' not in json_path:
            continue

        # Try both common image extensions
        img_path = json_path.replace('labels', 'images').replace('.json', '.png')
        if not os.path.exists(img_path):
            img_path = img_path.replace('.png', '.tif')

        if not os.path.exists(img_path):
            continue

        with open(json_path, 'r') as j:
            data = json.load(j)

        # xy features are the building polygons
        for feat in data['features']['xy']:
            damage = feat['properties'].get('subtype', 'no-damage')

            try:
                poly = wkt.loads(feat['wkt'])
                centroid = poly.centroid

                samples.append({
                    'img_path': img_path,
                    'label': label_map.get(damage, 0),
                    'center': (int(centroid.y), int(centroid.x))
                })
            except Exception:
                continue

    with open(output_pkl, 'wb') as p:
        pickle.dump(samples, p)

    print(f"Successfully saved {len(samples)} building samples to {output_pkl}")


if __name__ == "__main__":
    # Update these paths to match your xBD download location
    create_metadata_map("./data/test", "test_metadata.pkl")
    create_metadata_map("./data/hold", "hold_metadata.pkl")
