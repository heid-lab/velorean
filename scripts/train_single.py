"""Train the velocity field on one trajectory at one lag."""

import argparse

from velorean.config import Config
from velorean.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    Config.add_arguments(parser)
    cfg = Config.from_args(parser.parse_args())
    train(cfg)


if __name__ == "__main__":
    main()
