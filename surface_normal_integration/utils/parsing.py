# Copyright (c) Meta Platforms, Inc. and affiliates.

import argparse


def float_or_string(value):
    """Custom type for argparse to allow float or str."""
    try:
        return float(value)
    except ValueError:
        return value


def float_or_none(value):
    """Custom type for argparse to allow float or None."""
    if value.lower() == "none":
        return None
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid float or 'None'")


def int_string_or_none(value):
    """Custom type for argparse to allow int, string or None."""
    if value.lower() == "none":
        return None
    try:
        return int(value)
    except ValueError:
        if isinstance(value, str):
            return value.lower()
        else:
            raise argparse.ArgumentTypeError(
                f"'{value}' is not a valid int, str or 'None'"
            )
