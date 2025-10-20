setup with 'npm install'

run with 'node r2a.mjs'



Uses a local sentence transformer model (Xenova/all-MiniLM-L6-v2) to compute semantic embeddings

Clusters requirements using an internal K-Means algorithm (no external libs)

Outputs grouped requirements as clusters.json



Requirements

Node.js v18+ (tested on Node 20)

Internet access for the first run (downloads the model once, then caches it)
