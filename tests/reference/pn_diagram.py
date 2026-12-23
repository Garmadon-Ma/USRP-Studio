# Offline transliteration of supplied VI graph; NOT an NI runtime capture.
from __future__ import annotations
from typing import Any, NamedTuple
import copy
import ctypes

class ReferenceResult(NamedTuple):
    output_bit_stream: list[int]
    seed_out: int
_lv_first_call_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_138 = True
_lv_state_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_1473 = 0

def reference(total_bits: int=0, pn_sequence_order_9: int=9, seed_in_0xd6bf7df2: int=3602873842, reset_t: bool=True, primitive_polynomial_coeffs_without_msb: int=0, *, case_constantsee_context_help: int=1) -> ReferenceResult:
    global _lv_first_call_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_138
    first_call = _lv_first_call_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_138
    _lv_first_call_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_138 = False
    x__y = ctypes.c_uint32(1 << pn_sequence_order_9 if pn_sequence_order_9 >= 0 else 1 >> -pn_sequence_order_9).value
    x__y_536 = ctypes.c_uint32(4294967295 << pn_sequence_order_9 if pn_sequence_order_9 >= 0 else 4294967295 >> -pn_sequence_order_9).value
    not_x = ctypes.c_uint32(~x__y_536).value
    result = (first_call or reset_t) or total_bits == 0
    global _lv_state_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_1473
    state = _lv_state_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_1473
    while True:
        initialized_array = [0 for _ in range(total_bits)]
        state_2 = seed_in_0xd6bf7df2 if result else state
        state_3 = initialized_array
        for j in range(total_bits):
            case_output_654 = 0
            match case_constantsee_context_help:
                case 1:
                    case_output_203 = 0
                    match x__y & state_2:
                        case 0:
                            case_output_203 = state_2
                        case _:
                            result_154 = primitive_polynomial_coeffs_without_msb ^ state_2
                            x_equals_zero = result_154 & not_x == 0
                            case_output_203 = primitive_polynomial_coeffs_without_msb if x_equals_zero else result_154
                    case_output_654 = case_output_203
                case _:
                    case_output = 0
                    match x__y & state_2:
                        case 0:
                            case_output = state_2
                        case _:
                            case_output = primitive_polynomial_coeffs_without_msb ^ state_2
                    case_output_654 = case_output
            byte_integer = max(-128, min(127, int(round(case_output_654 & 1))))
            output_array = copy.deepcopy(state_3)
            if 0 <= j < len(output_array):
                output_array[j] = byte_integer
            seed_out = ctypes.c_uint32(case_output_654 + case_output_654).value
            output_bit_stream = output_array
            state_2 = seed_out
            state_3 = output_bit_stream
        state_updated = state_2
        break
    _lv_state_d_labview_07_labview_reference_xml_mod_calcuate_pn_bits_galois_d57bcd8e_reference_bdhb_xml_1473 = state_updated
    return ReferenceResult(output_bit_stream=state_3, seed_out=state_updated)