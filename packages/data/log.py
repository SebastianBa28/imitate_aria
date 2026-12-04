#!/usr/bin/env python3
"""
Build a LeRobot dataset from post_process.py output folders and (optionally) push it to the Hugging Face Hub.
The episode format is described in dataset_io.py.

    uv run python packages/data/log.py --overwrite                  # rebuild from every output/<recording>/
    uv run python packages/data/log.py --append output/demo23_nov24 # add these folders to the existing dataset
    uv run python packages/data/log.py --push                       # upload the dataset as it is (private)
    uv run python packages/data/log.py --overwrite --push --public  # options combine
    # Aria episodes (align.py first) in the robot base frame, each cut after the hand leaves the workspace:
    uv run python packages/data/log.py --overwrite --input output/wild output/scene --robot-frame --trim
(Aria folders first: the first episode sets the videos; in-scene episodes then use one camera, --scene-cam.)
(--align: the reference demo's table frame instead of the robot base; see dataset_io.py for all three frames.)

A recording already in the dataset (meta/sources.json) is skipped, so --append is safe to repeat.
Uploading needs a Hugging Face login once:  uv run hf auth login   (paste a token with write access)
"""
import argparse
import glob
import os
import shutil
import sys

from dataset_io import DEFAULT_REPO_ID, EpisodeError, EpisodeWriter, check_hub_login, push_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true",
                      help="delete the local dataset and rebuild it from every folder under --input")
    mode.add_argument("--append", nargs="+", metavar="FOLDER",
                      help="add these post_process output folders to the dataset (created if missing)")
    ap.add_argument("--input", nargs="+", default=["output"],
                    help="folder(s) with one sub-folder per recording (default: output/)")
    ap.add_argument("--scene-cam", default=None,
                    help="in-scene episodes in an Aria dataset: camera used as the Aria videos (default: the first)")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--root", default=None, help="local dataset folder (default: datasets/<repo name>)")
    ap.add_argument("--task", default=None,
                    help="task description stored with every frame (default: 'put the <object 0> in the <object 1>')")
    ap.add_argument("--align", action="store_true",
                    help="Aria episodes into the in-scene reference demo's table frame (<stem>_align.json, align.py)")
    ap.add_argument("--robot-frame", action="store_true",
                    help="everything into the robot base frame (T_base_world from world_base_calib.json; Aria episodes need "
                         "align.py first)")
    ap.add_argument("--trim", action="store_true",
                    help="cut each episode after the right hand last was in the workspace (dataset_io.trim_end)")
    ap.add_argument("--push", action="store_true", help="upload to the Hugging Face Hub at the end")
    ap.add_argument("--public", action="store_true", help="make the Hub dataset public (default: private)")
    args = ap.parse_args()
    if args.align and args.robot_frame:
        ap.error("--align and --robot-frame are exclusive (--robot-frame already includes the alignment)")
    if not (args.overwrite or args.append or args.push):
        ap.error("nothing to do: pass --overwrite, --append FOLDER... and/or --push")

    root = args.root or os.path.join("datasets", args.repo_id.split("/")[-1])
    if args.push:
        check_hub_login()

    if args.overwrite:
        folders = [os.path.dirname(p) for inp in args.input   # input order kept: the first episode sets the videos
                   for p in sorted(glob.glob(os.path.join(inp, "*", "*_aina.npz")))]
        if not folders:
            sys.exit(f"no <recording>/<recording>_aina.npz found under {', '.join(args.input)}")
        print(f"found {len(folders)} recording(s) under {', '.join(args.input)}")
        if os.path.exists(root):
            shutil.rmtree(root)
    else:
        folders = args.append or []

    if folders:
        try:
            writer = EpisodeWriter(root, args.repo_id, args.task, align=args.align, robot_frame=args.robot_frame,
                                   trim=args.trim, scene_cam=args.scene_cam)
        except EpisodeError as e:
            sys.exit(str(e))
        added = failed = 0
        with writer:
            for folder in folders:
                try:
                    added += writer.add(folder)
                except EpisodeError as e:
                    failed += 1
                    print(f"  skipping: {e}")
        print(f"{root}: added {added}, skipped {failed} with errors, {len(writer.sources)} episodes in total")
        if not writer.sources:
            sys.exit("the dataset is empty, nothing to push")

    if args.push:
        if not os.path.isdir(root):
            sys.exit(f"{root} does not exist")
        push_dataset(root, args.repo_id, private=not args.public)


if __name__ == "__main__":
    main()
