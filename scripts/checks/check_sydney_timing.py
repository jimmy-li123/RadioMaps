"""Inspect the proposed symbol-level pilot/data schedule without generating CSI."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from utils.data_helpers import pilot_cell_indices


def make_timing_plan(eta: int = config.DEFAULT_ETA):
    """Return active pilot cells and later data times, in seconds from slot 0."""
    antenna, subcarrier, symbol, active = pilot_cell_indices(eta)
    antenna, subcarrier, symbol = antenna[active], subcarrier[active], symbol[active]

    # Equal symbol lengths are an approximation for the first symbol-level study.
    symbol_s = config.SLOT_DURATION_S / config.NS
    pilot_times_s = (symbol + 0.5) * symbol_s
    beam_time_s = config.DATA_SYMBOL * symbol_s  # Start of data, after the last pilot.
    data_symbol = config.DATA_SYMBOL
    slot_offsets = np.asarray(config.SWEEP_DATA_SLOT_OFFSETS, dtype=int)
    data_times_s = slot_offsets * config.SLOT_DURATION_S + (data_symbol + 0.5) * symbol_s

    if np.any(slot_offsets < 0) or not np.all(pilot_times_s < beam_time_s):
        raise ValueError("The proposed schedule has an invalid pilot or slot time")
    if not np.all(beam_time_s < data_times_s):
        raise ValueError("Data must follow the beam decision")

    return {
        "position_time_s": 0.0,
        "pilot_antenna": antenna,
        "pilot_subcarrier": subcarrier,
        "pilot_symbol": symbol,
        "pilot_times_s": pilot_times_s,
        "beam_time_s": beam_time_s,
        "data_symbol": data_symbol,
        "data_subcarriers": np.arange(config.NC),
        "data_slot_offsets": slot_offsets,
        "data_times_s": data_times_s,
    }


def main():
    expected = {
        100: (32, [2, 5, 8, 11]),
        75: (24, [2, 5, 11]),
        50: (16, [2, 11]),
        25: (8, [2]),
    }
    for eta, (count, symbols) in expected.items():
        plan = make_timing_plan(eta)
        actual_symbols = np.unique(plan["pilot_symbol"]).tolist()
        occupied_cells, antenna_counts = np.unique(
            np.stack((plan["pilot_subcarrier"], plan["pilot_symbol"]), axis=1),
            axis=0, return_counts=True,
        )
        if (len(plan["pilot_antenna"]) != count or actual_symbols != symbols
                or len(occupied_cells) != count // config.PILOT_ANTENNAS_PER_CELL
                or not np.all(antenna_counts == config.PILOT_ANTENNAS_PER_CELL)):
            raise AssertionError(f"Unexpected {eta}% pilot mapping: {actual_symbols}")
        print(f"{eta}%: {count} antenna observations in {len(occupied_cells)} resource cells, symbols {actual_symbols}")
        if eta == 50:
            legacy_subcarriers = np.array([2, 3, 4, 5, 8, 9, 10, 11])[plan["pilot_antenna"] // 4]
            if not np.array_equal(plan["pilot_subcarrier"], legacy_subcarriers):
                raise AssertionError("The saved 50% RP checkpoint's subcarrier inputs changed")

    plan = make_timing_plan()
    print(f"Position report: {plan['position_time_s'] * 1e3:.3f} ms")
    for symbol in np.unique(plan["pilot_symbol"]):
        time_s = plan["pilot_times_s"][plan["pilot_symbol"] == symbol][0]
        print(f"Pilot symbol {symbol}: {time_s * 1e3:.3f} ms")
    print(f"Beam ready: {plan['beam_time_s'] * 1e3:.3f} ms")
    for offset, time_s in zip(plan["data_slot_offsets"], plan["data_times_s"]):
        age_ms = (time_s - plan["pilot_times_s"].max()) * 1e3
        print(f"Data slot {offset}, symbol {plan['data_symbol']}: {time_s * 1e3:.3f} ms; last-pilot age {age_ms:.3f} ms")


if __name__ == "__main__":
    main()
