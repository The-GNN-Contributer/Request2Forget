# Third-party sources and data

Request2Forget retrieves upstream implementations and model snapshots using the pinned revisions in `upstream/`. Their licenses, notices, and data-use terms apply to the corresponding materials.

| Resource | Primary source |
| --- | --- |
| Text2Forget | https://github.com/ImranAhsan23/Text2Forget |
| GNNDelete | https://github.com/mims-harvard/GNNDelete |
| D2DGN | https://github.com/MachineUnlearn/D2DGN |
| INPO | https://github.com/sh-qiangchen/INPO |
| SyntheT2C | https://github.com/ZGChung/SyntheT2C |
| Qwen3-8B | https://huggingface.co/Qwen/Qwen3-8B |
| Mistral-Nemo-Instruct-2407 | https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407 |
| BGE-small-en-v1.5 | https://huggingface.co/BAAI/bge-small-en-v1.5 |
| MovieLens 1M | https://grouplens.org/datasets/movielens/1m/ |
| Yelp Academic Dataset | https://business.yelp.com/data/resources/open-dataset/ |

Users obtain the raw datasets from their providers. The code archive contains neither raw provider datasets nor third-party model weights. Prepared record identities, request artifacts, and result releases should retain their dataset provenance and applicable terms. Upstream code retains its own attribution and license when fetched by `bootstrap`.

The method interfaces and shared-protocol adaptations are documented in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).
