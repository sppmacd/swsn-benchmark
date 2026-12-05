#!/usr/bin/env python3
"""Meta-train HAML on converted data and write its vector of every node.

Runs in HAML's Python 3.7 environment; lemb_bench.haml starts it as

    python haml_train.py --haml-root <checkout> --work-dir <dir> --name <name> --vectors <out.tsv> -- <main.py arguments>

HAML reads ./data/<name>.pkl and writes ./data/<name>_subgraph, so it runs with
--work-dir as its working directory and the HAML checkout stays clean. The
vectors are computed by export_haml_embeddings.py from the best checkpoint.
"""

import argparse
import os
import runpy
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--haml-root", required=True, help="HAML checkout (contains main.py)")
    parser.add_argument("--work-dir", required=True, help="working directory with data/<name>.pkl")
    parser.add_argument("--name", required=True)
    parser.add_argument("--vectors", required=True, help="output TSV")
    args, haml_arguments = parser.parse_known_args()
    if haml_arguments and haml_arguments[0] == "--":
        haml_arguments = haml_arguments[1:]

    # The model settings the exporter needs, with main.py's defaults.
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--emb_dim", default="200")
    model.add_argument("--num_layers", default="2")
    model.add_argument("--num_bases", default="4")
    model.add_argument("--gpu", default="cuda:0")
    settings, _ = model.parse_known_args(haml_arguments)

    root = os.path.abspath(os.path.expanduser(args.haml_root))
    work = os.path.abspath(args.work_dir)
    state = os.path.join(work, "state")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    os.chdir(work)
    sys.path.insert(0, root)
    sys.argv = [os.path.join(root, "main.py"), "--data_name", args.name, "--name", args.name,
                "--state_dir", state, "--log_dir", os.path.join(work, "log"),
                "--tb_log_dir", os.path.join(work, "tb")] + haml_arguments
    runpy.run_path(os.path.join(root, "main.py"), run_name="__main__")

    exporter = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_haml_embeddings.py")
    subprocess.run([sys.executable, exporter, "--haml-root", root,
                    "--data-pkl", os.path.join(work, "data", args.name + ".pkl"),
                    "--checkpoint", os.path.join(state, args.name, args.name + ".best"),
                    "--output", os.path.abspath(args.vectors), "--emb-dim", settings.emb_dim,
                    "--num-layers", settings.num_layers, "--num-bases", settings.num_bases,
                    "--gpu", settings.gpu], check=True)


if __name__ == "__main__":
    main()
