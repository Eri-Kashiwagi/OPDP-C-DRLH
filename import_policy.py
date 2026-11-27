"""Convert a checksum-verified original study checkpoint to portable actor arrays."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from policies import export_actor, load_policy
from protocol import ROOT

CHECKPOINTS = {
    "DRLH10": "091db70af8946c0ce14e0d39c252619c3128ac9e084d7662e7d06a6e18a31319",
    "DRLH50": "44be11d50c90c98b58117ab688a52f6b7cfca2f854d3ca966d58a69b7f2bd9d5",
    "DRLH50_operator_only": "5d2460630e366b03a55a7c46836ee982ae9259ee20f98014b9c6fd09abccad57",
    "DRLH50_parameter_only": "9577798ba8b53006dd56fbae7766fe82324979068a6a40a785bc73659d392092",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=CHECKPOINTS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "imported_policies")
    args = parser.parse_args()
    raw = args.checkpoint.read_bytes()
    if sha256(raw).hexdigest() != CHECKPOINTS[args.method]:
        raise ValueError(f"The checkpoint checksum differs from the study record for {args.method}.")
    with ZipFile(BytesIO(raw)) as archive:
        meta = json.loads(archive.read("data"))
        if meta["num_timesteps"] != 602112 or meta["seed"] != 0:
            raise ValueError("The checkpoint training seed or step count differs from the study record.")
        state = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
    output = args.output / args.method / "seed_0"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Select a new output directory for the imported policy.")
    info = export_actor(state, output, args.method, 0, 602112, True)
    load_policy(output, args.method)
    print(f"{args.method}, actor SHA-256 {info['actor_sha256']}")


if __name__ == "__main__":
    main()
