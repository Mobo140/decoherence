"""Inspect or trim only the project's reproducible states cache."""
import argparse
import json
from pathlib import Path
from src.blocks.cache_policy import prune


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--apply',action='store_true',help='Delete eligible cache entries; default is dry-run.')
    parser.add_argument('--max-mib',type=int,default=256)
    parser.add_argument('--min-free-mib',type=int,default=1024)
    parser.add_argument('--older-days',type=float,default=7)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    result=prune(root/'data/states',max_bytes=args.max_mib*1024**2,
                 min_free_bytes=args.min_free_mib*1024**2,
                 max_age_seconds=args.older_days*86400,apply=args.apply)
    print(json.dumps(dict(mode='apply' if args.apply else 'dry-run',**result),indent=2))


if __name__=='__main__':main()
