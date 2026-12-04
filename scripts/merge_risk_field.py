"""Merge a frozen backbone checkpoint with the risk head fitted on it (backbone weights kept verbatim).

Usage: python scripts/merge_risk_field.py BACKBONE_CHECKPOINT RISK_HEAD_CHECKPOINT OUTPUT
e.g.   python scripts/merge_risk_field.py runs/S-10y-warn/best.pt runs/risk/S-10y-warn/best.pt runs/risk/S-10y-warn/merged.pt
"""

import argparse

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("backbone", help="Frozen backbone checkpoint")
    parser.add_argument("risk_head", help="Checkpoint of the risk head fitted on it")
    parser.add_argument("output", help="Merged checkpoint")
    args = parser.parse_args()
    base = torch.load(args.backbone, map_location="cpu", weights_only=True)
    head = torch.load(args.risk_head, map_location="cpu", weights_only=True)
    merged = dict(head)
    state = dict(base["state_dict"])
    state.update({k: v for k, v in head["state_dict"].items() if k.startswith("hazard_head.")})
    merged["state_dict"], merged["raw_state_dict"] = state, None
    merged["merge_note"] = (
        f"{args.backbone} verbatim + hazard_head from {args.risk_head} (update {head['updates']})"
    )
    torch.save(merged, args.output)
    check = torch.load(args.output, map_location="cpu", weights_only=True)["state_dict"]
    assert all(torch.equal(check[k], v) for k, v in base["state_dict"].items())
    print("merged; backbone weights identical")


if __name__ == "__main__":
    main()
