"""Record how many rows each cleaning rule kept."""
import pandas as pd

RULE_LOG = []


def clear_log():
    RULE_LOG.clear()


def log_rule(table, rule, rows_in, rows_out, note=""):
    entry = {
        "table": table,
        "rule": rule,
        "rows_in": int(rows_in),
        "rows_out": int(rows_out),
        "rows_removed": int(rows_in) - int(rows_out),
        "note": note,
    }
    RULE_LOG.append(entry)
    print(f"  {rule}: {rows_in:,} rows in, {rows_out:,} out. {note}")


def save_log(path):
    log_table = pd.DataFrame(RULE_LOG)
    log_table.to_csv(path, index=False)
    return log_table
