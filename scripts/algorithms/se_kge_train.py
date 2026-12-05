#!/usr/bin/env python
"""Train SE-KGE on converted data and write the encoder's vector of every node.

Runs in SE-KGE's Python 2.7 environment; lemb_bench.se_kge starts it as

    python se_kge_train.py --se-kge-root <checkout> --vectors <out.tsv> --seed 15 -- <netquery.dbgeo.train arguments>

Training follows graphqa/netquery/dbgeo/train.py (only 1-chain queries exist;
the multi-edge query files are optional and absent). Afterwards every node of
every type is encoded by the trained encoder - its type's vector concatenated
with its location encoding - and written as "<node id>\\t<v1>\\t<v2>...".
"""

from __future__ import print_function

import argparse
import io
import os
import random
import sys

import numpy as np
import torch

BATCH = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--se-kge-root", required=True, help="SE-KGE checkout (contains graphqa/)")
    parser.add_argument("--vectors", required=True, help="output TSV")
    parser.add_argument("--seed", type=int, default=0)
    args, train_arguments = parser.parse_known_args()
    if train_arguments and train_arguments[0] == "--":
        train_arguments = train_arguments[1:]

    sys.path.insert(0, os.path.join(os.path.abspath(os.path.expanduser(args.se_kge_root)), "graphqa"))
    import netquery.trainer as trainer_module
    import netquery.utils as utils
    from netquery.dbgeo.data_utils import load_graph

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    options = trainer_module.make_args_parser().parse_args(train_arguments)
    options.device = utils.detect_cuda_device(options.device)
    graph, feature_modules, node_maps = load_graph(options.data_dir, options.embed_dim)
    if feature_modules is not None:
        graph.features = utils.cudify(feature_modules, node_maps, device=options.device)
    out_dims = {mode: options.embed_dim for mode in graph.relations}
    trainer = trainer_module.Trainer(options, graph, feature_modules, node_maps, out_dims, console=True)
    trainer.load_edge_data()
    trainer.load_multi_edge_query_data(load_geo_query=False)
    trainer.train()

    trainer.enc_dec.eval()
    rows = 0
    with io.open(args.vectors, "w", encoding="utf-8") as handle, torch.no_grad():
        for mode in sorted(node_maps):
            nodes = sorted(node for node in node_maps[mode] if node != -1)
            for start in range(0, len(nodes), BATCH):
                batch = nodes[start:start + BATCH]
                vectors = trainer.enc.forward(batch, mode).t().cpu().numpy()
                for node, vector in zip(batch, vectors):
                    handle.write(u"{}\t{}\n".format(node, u"\t".join(u"{:.6g}".format(float(v)) for v in vector)))
                    rows += 1
    print("Wrote {} node vectors of dimension {} to {}".format(rows, vectors.shape[1], args.vectors))


if __name__ == "__main__":
    main()
