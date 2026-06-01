from __future__ import annotations

import pandas as pd


def fmt_table(df: pd.DataFrame, columns: list[str]) -> str:
    local = df[columns].copy()
    for col in local.columns:
        if pd.api.types.is_float_dtype(local[col]):
            local[col] = local[col].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    return local.to_markdown(index=False)
