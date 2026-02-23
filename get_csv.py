from pathlib import Path
import csv

folder_path = Path("./beat_prob")
result = []
if folder_path.exists():
    # .iterdir() iterates over the directory
    # .is_file() checks if the entry is a file (not a folder)
    files = [f.stem for f in folder_path.iterdir() if f.is_file() and f.suffix == ".npy"]
    for f in files:
        
        print(f)
        result.append({
            "audio_name": f,
            "beat_path": f"./beat_prob/{f}.npy",
            "posteriorgram_path": f"./raw_logits/{f}.pkl",
            "result_path": f"./expect_prob_table/{f}.npy"
        })
    csv_filename = "dataset.csv"
    headers = [k for k,_ in result[0].items()]
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers)

        writer.writeheader()
        writer.writerows(result)
else:
    print("Directory not found.")
    
    