#!/usr/bin/env python3
"""Print the prompt and both models' answers for given prompt ids.

Reads outputs.json written by tuneguard.py. It does not assume a specific
layout: it walks the whole file and collects every record whose "id" equals
the requested id (or that sits under a key equal to that id), then prints
all fields of each match together with its path (e.g. baseline / [16]).

Usage:
    python3 show.py 17 18 19
    python3 show.py 17-19 23-30
    python3 show.py 12 > /tmp/id12.txt     # then open in an editor (RTL-safe)
    python3 show.py --schema               # print the file's structure
"""
import argparse
import json


def parse_ids(items):
    ids = []
    for item in items:
        if "-" in item:
            start, end = item.split("-", 1)
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(item))
    return ids


def walk(node, path, target, found):
    if isinstance(node, dict):
        if str(node.get("id")) == str(target):
            found.append((path, node))
            return
        for key, value in node.items():
            if str(key) == str(target) and isinstance(value, (dict, str)):
                found.append((path + [str(key)], value))
            else:
                walk(value, path + [str(key)], target, found)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            walk(value, path + [f"[{index}]"], target, found)


def show(path, record):
    label = " / ".join(path) if path else "(root)"
    print(f"--- {label}")
    if isinstance(record, str):
        print(record)
        print()
        return
    for key, value in record.items():
        if isinstance(value, str):
            print(f"[{key}]")
            print(value)
        else:
            print(f"[{key}] {json.dumps(value, ensure_ascii=False)}")
    print()


def schema(node, depth=0, max_depth=3):
    pad = "  " * depth
    if isinstance(node, dict):
        for key, value in list(node.items())[:8]:
            print(f"{pad}{key}: {type(value).__name__}")
            if depth < max_depth:
                schema(value, depth + 1, max_depth)
    elif isinstance(node, list) and node:
        print(f"{pad}[0] of {len(node)}: {type(node[0]).__name__}")
        if depth < max_depth:
            schema(node[0], depth + 1, max_depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("ids", nargs="*", help="prompt ids, e.g. 17 18 or 17-19")
    parser.add_argument("--file", default="outputs.json")
    parser.add_argument("--schema", action="store_true", help="print file structure")
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as handle:
        data = json.load(handle)

    if args.schema:
        schema(data)
        return
    if not args.ids:
        parser.error("give at least one id, or use --schema")

    for target in parse_ids(args.ids):
        print("=" * 60)
        print(f"id {target}")
        found = []
        walk(data, [], target, found)
        if not found:
            print("(not found; run with --schema to see the file layout)")
            continue
        for path, record in found:
            show(path, record)


if __name__ == "__main__":
    main()
