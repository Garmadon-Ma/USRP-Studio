# Original PSK map graph; offline reference, not NI runtime output.
from __future__ import annotations
from typing import Any, NamedTuple
from types import SimpleNamespace
def mod_generate_psk_symbol_map_validate(symbol_map):
    return SimpleNamespace(bits_per_symbol=len(symbol_map).bit_length()-1)
def mod_set_error_source():
    pass
import math

class ReferenceResult(NamedTuple):
    symbol_map: list[Any]
    bits_per_symbol: int

def reference(symbol_values: list[int] | None=None) -> ReferenceResult:
    symbol_values = symbol_values or []
    symbol_map = None
    bits_per_symbol = 0
    mod_generate_psk_symbol_map_validate_result = mod_generate_psk_symbol_map_validate(symbol_map=symbol_values)
    mod_set_error_source()
    case_output = None
    size = len(symbol_values)
    symbol_maps = []
    for i in range(size):
        index_of_element = next((j for j in range(int(0), len(symbol_values)) if symbol_values[j] == i), -1)
        x1 = index_of_element * 2 + 1
        quotient = x1 * 3.141592653589793 / size if size else math.nan if x1 * 3.141592653589793 == 0 or math.isnan(x1 * 3.141592653589793) else math.copysign(math.inf, x1 * 3.141592653589793) * math.copysign(1.0, size)
        result = 1.0 * complex(math.cos(quotient), math.sin(quotient))
        symbol_maps.append(result)
    case_output = symbol_maps
    symbol_map = case_output
    bits_per_symbol = mod_generate_psk_symbol_map_validate_result.bits_per_symbol
    return ReferenceResult(symbol_map=symbol_map, bits_per_symbol=bits_per_symbol)