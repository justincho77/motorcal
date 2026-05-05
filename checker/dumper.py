#!/usr/bin/env python3
import argparse
import csv
import odrive

FIELDS = [
    "seq",                              # 0
    "trigger_reason",                   # 1
    "axis_state",                       # 2
    "mode",                             # 3
    "pos_abs_raw",                      # 4
    "pos_abs_latched",                  # 5
    "abs_spi_updated",                  # 6
    "abs_sample_accepted",              # 7
    "abs_reject_reason",                # 8
    "delta_enc",                        # 9
    "max_valid_delta_counts",           # 10
    "count_in_cpr_before",              # 11
    "count_in_cpr_after",               # 12
    "shadow_count_before",              # 13
    "shadow_count_after",               # 14
    "pos_estimate_counts_before",       # 15
    "pos_estimate_counts_after",        # 16
    "pos_cpr_counts_before",            # 17
    "pos_cpr_counts_after",             # 18
    "vel_estimate_counts_before",       # 19
    "vel_estimate_counts_after",        # 20
    "delta_pos_counts",                 # 21
    "delta_pos_cpr_counts",             # 22
]

INT_FIELDS = {
    "seq", "trigger_reason", "axis_state", "mode", "pos_abs_raw",
    "pos_abs_latched", "abs_spi_updated", "abs_sample_accepted",
    "abs_reject_reason", "delta_enc", "max_valid_delta_counts",
    "count_in_cpr_before", "count_in_cpr_after", "shadow_count_before",
    "shadow_count_after",
}

TRIGGER_REASONS = {
    0: "NONE",
    1: "DELTA_POS_COUNTS_GT_2_TURNS",
    2: "ESTIMATE_SHADOW_MISMATCH_GT_2_TURNS",
    3: "POS_ESTIMATE_OUT_OF_RANGE_CLOSED_LOOP_PM5",
    4: "LEFT_CLOSED_LOOP",
}


def convert(field_name, value):
    value = float(value)
    if field_name in INT_FIELDS:
        return int(round(value))
    return value


def get_optional(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", type=int, default=0, choices=[0, 1])
    parser.add_argument("--out", default="encoder_debug_dump.csv")
    parser.add_argument("--samples", type=int, default=None,
                        help="Override sample count. If omitted, uses debug_get_size().")
    parser.add_argument("--clear-first", action="store_true",
                        help="Arm/clear the onboard debug buffer before reproducing the event.")
    args = parser.parse_args()

    print("Finding ODrive...")
    odrv = odrive.find_any()
    axis = odrv.axis0 if args.axis == 0 else odrv.axis1
    enc = axis.encoder

    if args.clear_first:
        print("Clearing/arming encoder debug buffer...")
        enc.debug_clear()
        print("Now reproduce the event, then rerun without --clear-first to dump.")
        return

    if not hasattr(enc, "debug_get_val"):
        raise RuntimeError("axis.encoder.debug_get_val is not exposed over USB/Fibre")

    if args.samples is not None:
        n = args.samples
    else:
        n = int(enc.debug_get_size())

    frozen = get_optional(enc, "enc_debug_frozen", None)
    trigger = get_optional(enc, "enc_debug_trigger_reason", None)
    write_idx = get_optional(enc, "enc_debug_write_idx", None)
    print(f"frozen={frozen}, trigger={trigger}, write_idx={write_idx}, samples={n}")
    if trigger is not None:
        print(f"trigger_name={TRIGGER_REASONS.get(int(trigger), 'UNKNOWN')}")

    rows = []
    for sample_idx in range(n):
        row = {}
        for field_idx, field_name in enumerate(FIELDS):
            value = enc.debug_get_val(sample_idx, field_idx)
            row[field_name] = convert(field_name, value)
        rows.append(row)

    rows.sort(key=lambda r: r["seq"])

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} samples to {args.out}")

    triggered = [r for r in rows if r["trigger_reason"] != 0]
    if triggered:
        print("Trigger rows:")
        for r in triggered:
            reason = TRIGGER_REASONS.get(r["trigger_reason"], "UNKNOWN")
            pos_turns = r["pos_estimate_counts_after"] / 16384.0
            print(
                f"  seq={r['seq']} reason={r['trigger_reason']}({reason}) "
                f"axis_state={r['axis_state']} pos_est_counts={r['pos_estimate_counts_after']:.3f} "
                f"pos_est_turns_if_cpr16384={pos_turns:.6f} shadow={r['shadow_count_after']} "
                f"pos_abs={r['pos_abs_latched']} delta_enc={r['delta_enc']}"
            )
    else:
        print("No trigger row found in the dumped buffer.")


if __name__ == "__main__":
    main()
