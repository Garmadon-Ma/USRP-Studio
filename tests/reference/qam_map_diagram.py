# Original QAM map graph; offline reference, not NI runtime output.
from __future__ import annotations
from typing import Any, NamedTuple
from types import SimpleNamespace
def mod_generate_qam_symbol_map_validate(symbol_values):
    count=sum(v>=0 for row in symbol_values for v in row)
    return SimpleNamespace(output_of_values=count,bits_per_symbol=count.bit_length()-1)
def mod_set_error_source():
    pass
import copy
import math

class ReferenceResult(NamedTuple):
    symbol_map: list[Any]
    bits_per_symbol: int

def reference(symbol_values: list[list[int]] | None=None) -> ReferenceResult:
    symbol_values = symbol_values or []
    symbol_map = None
    bits_per_symbol = 0
    mod_generate_qam_symbol_map_validate_result = mod_generate_qam_symbol_map_validate(symbol_values=symbol_values)
    mod_set_error_source()
    case_output_657 = None
    size = [len(symbol_values), len(symbol_values[0]) if symbol_values else 0]
    initialized_array = [0j for _ in range(mod_generate_qam_symbol_map_validate_result.output_of_values)]
    indexed_array = size
    array_index_0 = 0
    element_0 = indexed_array[array_index_0] if 0 <= array_index_0 < len(indexed_array) else 0
    quotient = element_0 / 2.0 if 2.0 else math.nan if element_0 == 0 or math.isnan(element_0) else math.copysign(math.inf, element_0) * math.copysign(1.0, 2.0)
    state = initialized_array
    items = quotient - 0.5
    for i, symbol_value in enumerate(symbol_values):
        state_2 = state
        for j, symbol_value_item in enumerate(symbol_value):
            case_output = None
            if symbol_value_item >= 0:
                result = j - items + 1j * (items - i)
                output_array = copy.deepcopy(state_2)
                if 0 <= symbol_value_item < len(output_array):
                    output_array[symbol_value_item] = result
                case_output = output_array
            else:
                case_output = state_2
            state_2_updated = case_output
            state_2 = state_2_updated
        state_updated = state_2
        state = state_updated
    radius = [abs(_e0) for _e0 in state]
    max_value = max(radius) if radius else 0
    quotient_593 = [_e0 / max_value for _e0 in state]
    case_output_657 = quotient_593
    symbol_map = case_output_657
    bits_per_symbol = mod_generate_qam_symbol_map_validate_result.bits_per_symbol
    return ReferenceResult(symbol_map=symbol_map, bits_per_symbol=bits_per_symbol)