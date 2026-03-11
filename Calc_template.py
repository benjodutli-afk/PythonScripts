"""
Copy this file, rename it, and drop it into bpdb/calculations/.
It will be auto-discovered and appear in the Calculation tab.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Literal
import numpy as np
import pandas as pd

# --- Parameter definitions the UI can render ---
@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: Literal["float", "int", "choice", "bool", "text"]
    default: object
    choices: Optional[List[str]] = None
    help: str = ""

@dataclass(frozen=True)
class VarInput:
    key: str         # e.g. "C"
    label: str       # e.g. "Concentration"
    required: bool = True

@dataclass(frozen=True)
class CalculationDefinition:
    id: str
    name: str
    description: str
    formula_latex: str
    var_inputs: List[VarInput]
    params: List[Param]
    output_name_default: str
    compute: Callable[..., pd.DataFrame]  # or pd.Series depending on your app


def compute_my_calc(
    data: Dict[str, pd.DataFrame],
    selected: Dict[str, str],
    params: Dict[str, object],
) -> pd.DataFrame:
    """
    data: dict of variable_name -> dataframe with at least columns ["Time [h]", "Value"]
    selected: maps var_inputs key -> chosen variable name, e.g. {"C": "Glucose [mM]"}
    params: maps param key -> value, already parsed from UI widgets
    """
    C_name = selected["C"]
    dfC = data[C_name].copy()  # expects Time [h], Value

    # Example: compute moving difference (placeholder)
    dfC = dfC.sort_values("Time [h]")
    dt = dfC["Time [h]"].diff()
    dC = dfC["Value"].diff()
    out = dC / dt

    res = pd.DataFrame({
        "Time [h]": dfC["Time [h]"],
        "Value": out,
    })
    return res


def get_calculation() -> CalculationDefinition:
    return CalculationDefinition(
        id="my_calc_v1",
        name="My new calculation",
        description="Explain briefly what it does and when to use it.",
        formula_latex=r"y(t)=\frac{\Delta C}{\Delta t}",
        var_inputs=[
            VarInput("C", "Concentration variable"),
        ],
        params=[
            Param("min_dt_h", "Minimum Δt [h]", "float", 0.5, help="Ignore intervals smaller than this."),
        ],
        output_name_default="MyCalc",
        compute=compute_my_calc,
    )
