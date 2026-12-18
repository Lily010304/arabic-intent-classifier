"""Download the ArBanking77 CSV files (SinaLab, Birzeit University, CC BY-SA 4.0).

The data is not stored in this repository. Please cite the authors:
Jarrar, Abu Ayyash, Hammouda, Khalilia. "ArBanking77: Intent Detection Neural Model and a New
Dataset in Modern and Dialectical Arabic", ArabicNLP 2023.
"""

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/SinaLab/ArBanking77/main/data/"
FILES = [
    "Banking77_Arabized_MSA_PAL_train.csv",
    "Banking77_Arabized_MSA_PAL_val.csv",
    "Banking77_Arabized_MSA_test.csv",
    "Banking77_Arabized_PAL_test.csv",
    "Banking77_Arabized_Saudi_test.csv",
    "Banking77_Arabized_Moroccan_test.csv",
    "Banking77_Arabized_Tunisian_test.csv",
]


def main(target: str = "data") -> int:
    out = Path(target)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = out / name
        if dest.exists():
            print(f"have {name}")
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(BASE + name, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:2]))
