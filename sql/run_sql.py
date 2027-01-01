"""Stage 4: run the numbered .sql files in order, with the window sizes from settings.py filled in."""
from pathlib import Path

import duckdb

from template import render

SQL_DIR = Path(__file__).resolve().parent
DB_PATH = SQL_DIR.parent / "data" / "nse_liquidity.duckdb"


def main():
    connection = duckdb.connect(str(DB_PATH))
    sql_files = sorted(SQL_DIR.glob("0*.sql"))
    for sql_file in sql_files:
        print(f"running {sql_file.name}")
        connection.execute(render(sql_file.read_text(encoding="utf-8")))
    connection.close()


if __name__ == "__main__":
    main()
