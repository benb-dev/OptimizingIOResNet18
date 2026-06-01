import os
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from shapely import wkt


class XBDPreprocessor:
    def __init__(self, root_dir, output_file="dataset_cache_full.pkl"):
        self.root_dir = root_dir
        self.output_file = output_file
        self.images_dir = os.path.join(root_dir, 'tier1', 'images')
        self.labels_dir = os.path.join(root_dir, 'tier1', 'labels')

        self.label_map = {
            "no-damage": 0,
            "minor-damage": 1,
            "major-damage": 2,
            "destroyed": 3
        }

    @staticmethod
    def _parse_single_json(args):
        """
        Static helper to handle the heavy lifting for a single file.
        Returns a list of dictionaries containing building metadata.
        """
        json_path, labels_dir, images_dir, label_map = args
        local_samples = []

        try:
            full_json_path = os.path.join(labels_dir, json_path)
            with open(full_json_path, 'r') as f:
                data = json.load(f)

            img_name = json_path.replace('.json', '.tif')
            img_path = os.path.join(images_dir, img_name)

            if not os.path.exists(img_path):
                return []

            for building in data['features']['xy']:
                damage_type = building['properties']['subtype']

                if damage_type in label_map:
                    # We extract the centroid here to save the model from doing
                    # WKT math during training
                    poly = wkt.loads(building['wkt'])
                    centroid = poly.centroid

                    local_samples.append({
                        'img_path': img_path,
                        'center': (int(centroid.y), int(centroid.x)),
                        'label': label_map[damage_type]
                    })
        except Exception:
            return []

        return local_samples

    def run(self):
        print(f"Scanning directory: {self.labels_dir}")
        json_files = [f for f in os.listdir(self.labels_dir) if '_post_disaster.json' in f]

        if not json_files:
            print("No JSON files found! Check your directory structure.")
            return

        tasks = [(jf, self.labels_dir, self.images_dir, self.label_map) for jf in json_files]

        print(f"Found {len(json_files)} files. Starting multiprocessing...")
        all_samples = []

        with ProcessPoolExecutor() as executor:
            results = list(tqdm(executor.map(self._parse_single_json, tasks), total=len(tasks)))

        for sublist in results:
            all_samples.extend(sublist)

        print(f"\nProcessing Complete!")
        print(f"Total building patches found: {len(all_samples)}")

        with open(self.output_file, 'wb') as f:
            pickle.dump(all_samples, f)
        print(f"Metadata saved to {self.output_file}")


if __name__ == "__main__":
    DATA_ROOT = "./data"
    preprocessor = XBDPreprocessor(DATA_ROOT)
    preprocessor.run()
