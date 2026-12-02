"""
example_client.py

Minimal WebSocket client template for querying a running OASIS policy server from a robot PC.

Usage:
    python realworld_deployment/example_client.py --host localhost --port 8000 \
        --instruction "pick up the cube"
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from realworld_deployment.websocket_policy import WebsocketClientPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal OASIS WebSocket client example / connectivity test.")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--instruction", type=str, default="pick up the cube")
    parser.add_argument("--num_queries", type=int, default=3)
    args = parser.parse_args()

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    meta = client.get_server_metadata()
    print("Connected. Server metadata:", meta)

    proprio_dim = int(meta.get("proprio_dim", 8))
    num_images = int(meta.get("num_images_in_input", 2))

    try:
        for i in range(args.num_queries):
            obs = {
                "full_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "instruction": args.instruction,
            }
            if num_images > 1:
                obs["wrist_image"] = np.zeros((256, 256, 3), dtype=np.uint8)
            if meta.get("use_proprio", True):
                obs["state"] = np.zeros((proprio_dim,), dtype=np.float32)

            resp = client.infer(obs)
            actions = resp["actions"]
            trajs = resp["predicted_trajs"]
            timing = resp.get("server_timing", {})
            print(
                f"[Query {i + 1}/{args.num_queries}] actions={actions.shape} ({actions.dtype}), "
                f"predicted_trajs={trajs.shape}, timing={timing}"
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
