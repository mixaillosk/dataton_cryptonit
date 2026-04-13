import pandas as pd
import argparse
from collections import Counter


def check_csv(csv_path: str):
    print(f"📂 Checking file: {csv_path}")
    df = pd.read_csv(csv_path)

    print("=" * 60)
    print(f"Total rows: {len(df)}")
    print("=" * 60)

    # --------------------------------------------------
    # 1️⃣ Дубликаты filepath
    # --------------------------------------------------
    dup_filepaths = df[df.duplicated("filepath", keep=False)]

    if len(dup_filepaths) > 0:
        print(f"❌ Duplicate filepaths found: {len(dup_filepaths)} rows")
        print(dup_filepaths.head())
    else:
        print("✅ No duplicate filepaths")

    print("-" * 60)

    # --------------------------------------------------
    # 2️⃣ Полные дубликаты строк
    # --------------------------------------------------
    dup_rows = df[df.duplicated(keep=False)]

    if len(dup_rows) > 0:
        print(f"❌ Fully duplicated rows found: {len(dup_rows)}")
        print(dup_rows.head())
    else:
        print("✅ No fully duplicated rows")

    print("-" * 60)

    # --------------------------------------------------
    # 3️⃣ Проверка соседей
    # --------------------------------------------------
    duplicate_neighbors_rows = []
    self_neighbors_rows = []

    for idx, row in df.iterrows():
        neighbors = str(row["neighbours"]).split(",")

        # удалим возможные пробелы
        neighbors = [n.strip() for n in neighbors if n.strip() != ""]

        # 🔁 Дубликаты внутри одной строки
        if len(neighbors) != len(set(neighbors)):
            duplicate_neighbors_rows.append(idx)

        # 🔁 Сам себя
        if str(idx) in neighbors:
            self_neighbors_rows.append(idx)

    if duplicate_neighbors_rows:
        print(f"❌ Rows with duplicated neighbours inside: {len(duplicate_neighbors_rows)}")
        print("Examples:", duplicate_neighbors_rows[:10])
    else:
        print("✅ No duplicated neighbours inside rows")

    if self_neighbors_rows:
        print(f"❌ Rows where object is its own neighbour: {len(self_neighbors_rows)}")
        print("Examples:", self_neighbors_rows[:10])
    else:
        print("✅ No self-neighbours found")

    print("-" * 60)

    # --------------------------------------------------
    # 4️⃣ Одинаковые списки соседей
    # --------------------------------------------------
    normalized_neighbors = df["neighbours"].apply(
        lambda x: ",".join(sorted(str(x).split(",")))
    )

    dup_neighbor_sets = normalized_neighbors[normalized_neighbors.duplicated(keep=False)]

    if len(dup_neighbor_sets) > 0:
        print(f"⚠ Rows with identical neighbour sets: {len(dup_neighbor_sets)}")
        print("Examples indices:", dup_neighbor_sets.index.tolist()[:10])
    else:
        print("✅ No identical neighbour sets")

    print("=" * 60)
    print("✅ Check complete")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check duplicates in submission CSV")
    parser.add_argument("--csv", type=str, required=True, help="Path to submission.csv")
    args = parser.parse_args()

    check_csv(args.csv)