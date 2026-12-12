import argparse

from .server import serve

parser = argparse.ArgumentParser(description="Sandevistan Studio")
parser.add_argument("--port", type=int, default=8796)
parser.add_argument("--dev", action="store_true")
args = parser.parse_args()
serve(args.port, args.dev)
