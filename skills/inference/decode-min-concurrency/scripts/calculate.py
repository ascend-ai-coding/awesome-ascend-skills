#!/usr/bin/env python3
import argparse
import json
from fractions import Fraction
from math import ceil

DEFAULTS = {
    "L_in": 4096,
    "L_out": 1024,
    "T_limit_ms": 35,
    "S": 2000,
    "P_in_tput": 20000,
    "gpus_P": 8,
    "gpus_D": 8,
    "dp_D": 16,
    "num_blocks_D": 4300,
    "block_size": 128,
    "N_D": 1,
}
DECIMAL_FIELDS = {"T_limit_ms", "S", "P_in_tput"}


def positive_fraction(value):
    try:
        number = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError("expected a finite positive number") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def positive_int(value):
    number = positive_fraction(value)
    if number.denominator != 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(number)


def calculate(p):
    seq_len = p["L_in"] + p["L_out"]
    t_sec = Fraction(p["T_limit_ms"]) / 1000
    rps_p = Fraction(p["P_in_tput"]) / p["L_in"]
    c_max = Fraction(p["dp_D"] * p["num_blocks_D"] * p["block_size"], seq_len)
    denominator = seq_len - p["S"] * p["gpus_P"] / rps_p
    d_gpus = p["N_D"] * p["gpus_D"]
    result = {
        "seq_len": seq_len,
        "T_sec": t_sec,
        "rps_P": rps_p,
        "c_max": c_max,
        "D_GPUs": d_gpus,
        "denominator": denominator,
        "denominator_valid": denominator > 0,
    }
    if denominator <= 0:
        return result

    c_min = p["S"] * t_sec * p["L_out"] * p["gpus_D"] / denominator
    d_out_tput = c_min / t_sec
    rps_d = d_out_tput / p["L_out"]
    rps = p["N_D"] * rps_d
    n_p = rps / rps_p
    p_gpus = n_p * p["gpus_P"]
    total_gpus = p_gpus + d_gpus
    sys_in = rps * p["L_in"]
    sys_out = rps * p["L_out"]
    result.update(
        c_D_min=c_min,
        c_D_integer=ceil(c_min),
        capacity_ok=c_min <= c_max,
        integer_capacity_ok=ceil(c_min) <= c_max,
        D_out_tput=d_out_tput,
        rps_D=rps_d,
        N_P=n_p,
        P_D_ratio=n_p / p["N_D"],
        RPS=rps,
        sys_in_tput=sys_in,
        sys_out_tput=sys_out,
        P_GPUs=p_gpus,
        total_GPUs=total_gpus,
        actual_S=(sys_in + sys_out) / total_gpus,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Calculate minimum concurrency per Decode instance.")
    for name, default in DEFAULTS.items():
        converter = positive_fraction if name in DECIMAL_FIELDS else positive_int
        parser.add_argument(f"--{name}", type=converter, help=f"default: {default}")
    overrides = {name: value for name, value in vars(parser.parse_args()).items() if value is not None}
    params = DEFAULTS | overrides
    print(json.dumps({
        "params": params,
        "defaulted": [name for name in DEFAULTS if name not in overrides],
        "results": calculate(params),
    }, default=float, indent=2))


if __name__ == "__main__":
    main()