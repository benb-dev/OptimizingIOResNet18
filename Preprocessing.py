import os
import pickle
from tqdm import tqdm
from multiprocessing import Pool, freeze_support
from worker import save_patch_worker


def run():
    # change for each dataset... train, test, hold
    PICKLE_FILE = "hold_metadata.pkl"
    OUTPUT_DIR = "./data/xBD_Holds_Patches_256"

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(PICKLE_FILE, 'rb') as f:
        samples = pickle.load(f)

    print(f"Starting extraction for {len(samples)} samples...")

    tasks = [(s, OUTPUT_DIR, 256) for s in samples]

    with Pool(processes=4) as pool:
        results = list(tqdm(pool.imap(save_patch_worker, tasks), total=len(tasks)))

    successes = [r for r in results if r == "Success"]
    errors = [r for r in results if r != "Success"]

    print(f"\nResults: {len(successes)} successful, {len(errors)} failed.")
    if errors:
        print(f"Sample error: {errors[0]}")


if __name__ == "__main__":
    freeze_support()
    run()
