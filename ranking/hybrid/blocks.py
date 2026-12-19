import os
from pathlib import Path
from time import perf_counter

import duckdb


def save(
        name,
        table
):

    dest = Path("features") / (name + ".parquet")
    if not table.columns.is_unique:
        raise ValueError("Repeated feature column")

    with duckdb.connect(config={"threads": 2}) as db:
        db.register("data_block", table)
        db.execute(f"COPY data_block TO '{dest}.tmp' (FORMAT PARQUET)")

    os.replace(str(dest) + ".tmp", dest)

    print(
        name,
        table.shape,
        round(perf_counter() - begin, 2),
    )


begin = perf_counter()
