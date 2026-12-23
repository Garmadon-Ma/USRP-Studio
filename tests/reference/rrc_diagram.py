# Offline transliteration of supplied VI graph; NOT an NI runtime capture.
from __future__ import annotations
from typing import Any, NamedTuple
import math

class ReferenceResult(NamedTuple):
    filter_coefficients: list[float]
    srrc: list[float]

def reference(samples_per_symbol_16: int=16, filter_length_3: int=3, alpha_05: float=0.5) -> ReferenceResult:
    filter_coefficients = None
    result = 1.0 / samples_per_symbol_16
    sum_ = 1.0 + alpha_05
    difference = 1.0 - alpha_05
    product = alpha_05 * 4.0
    result_620 = math.sqrt(result)
    product_388 = result * sum_ * 3.141592653589793
    product_254 = 3.141592653589793 * result * difference
    floorxy = samples_per_symbol_16 * filter_length_3 // 2
    product_263 = result * product
    quotient = product / 3.141592653589793 if 3.141592653589793 else math.nan if product == 0 or math.isnan(product) else math.copysign(math.inf, product) * math.copysign(1.0, 3.141592653589793)
    values = []
    items = 3.141592653589793 * result
    for i in range(floorxy + 1):
        product_267 = i * product_263
        difference_354 = 1.0 - product_267 * product_267
        in_range = -1e-07 <= difference_354 <= 1e-07
        case_output = 0.0
        if in_range:
            product_538 = i * items * (i * items)
            result_813 = math.cos(i * product_254)
            result_829 = __import__('math').sin(i * product_254)
            result_873 = __import__('math').sin(i * product_388)
            product_1044 = i * items * result_813 * difference
            product_946 = 1.0 / product_538 * 3.141592653589793 * (result_829 - product_1044) * (1.0 / product)
            sum__713 = result_873 * sum_ + product_946
            quotient_548 = sum__713 / (2.0 * product_267) if 2.0 * product_267 else math.nan if sum__713 == 0 or math.isnan(sum__713) else math.copysign(math.inf, sum__713) * math.copysign(1.0, 2.0 * product_267)
            case_output = quotient_548
        else:
            result_417 = 1.0 if i * product_254 == 0 else math.sin(i * product_254) / (i * product_254)
            result_498 = math.cos(i * product_388)
            sum__449 = difference * result_417 + quotient * result_498
            quotient_518 = sum__449 / difference_354 if difference_354 else math.nan if sum__449 == 0 or math.isnan(sum__449) else math.copysign(math.inf, sum__449) * math.copysign(1.0, difference_354)
            case_output = quotient_518
        values.append(case_output)
    product_589 = [result_620 * _e0 for _e0 in values]
    subarray = product_589[1:]
    reversed_array = subarray[::-1]
    filter_coefficients = [*reversed_array, *product_589]
    return ReferenceResult(filter_coefficients=filter_coefficients, srrc=filter_coefficients)