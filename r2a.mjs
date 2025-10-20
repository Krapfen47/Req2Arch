import fs from "fs";
import { pipeline } from "@xenova/transformers";

// simple K-Means function for clustering
function kMeans(data, k, maxIterations = 100) {
  const n = data.length;
  const dim = data[0].length;

  // initialize random centroids
  let centroids = Array.from({ length: k }, () => data[Math.floor(Math.random() * n)].slice());
  let clusters = new Array(n).fill(0);

  for (let iter = 0; iter < maxIterations; iter++) {
    // assign points to closest centroid
    for (let i = 0; i < n; i++) {
      let minDist = Infinity;
      let cid = 0;
      for (let j = 0; j < k; j++) {
        let dist = 0;
        for (let d = 0; d < dim; d++) {
          dist += (data[i][d] - centroids[j][d]) ** 2;
        }
        if (dist < minDist) {
          minDist = dist;
          cid = j;
        }
      }
      clusters[i] = cid;
    }

    // update centroids
    const sums = Array.from({ length: k }, () => Array(dim).fill(0));
    const counts = Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const c = clusters[i];
      counts[c]++;
      for (let d = 0; d < dim; d++) sums[c][d] += data[i][d];
    }
    for (let j = 0; j < k; j++) {
      if (counts[j] === 0) continue;
      for (let d = 0; d < dim; d++) centroids[j][d] = sums[j][d] / counts[j];
    }
  }

  return clusters;
}


async function main() {

  const text = fs.readFileSync("jbb2015.txt", "utf-8");
    // const text = fs.readFileSync("formattedRequirements.txt", "utf-8");

  // const text = fs.readFileSync("requirements.txt", "utf-8");
  const requirements = text.split("\n").map(l => l.trim()).filter(Boolean);

  if (requirements.length === 0) {
    console.log("❌ No requirements found in requirements.txt");
    return;
  }

  console.log(`📄 Loaded ${requirements.length} requirements`);
  console.log("🧠 Loading local embedding model (this may take a minute the first time)...");

  // Load embedding model
  const embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  console.log("✅ Model loaded!");
  console.log("🔍 Generating sentence embeddings...");

  const embeddings = [];
  for (let i = 0; i < requirements.length; i++) {
    const req = requirements[i];
    console.log(`  → [${i + 1}/${requirements.length}] Embedding: "${req}"`);
    const output = await embedder(req, { pooling: "mean", normalize: true });
    embeddings.push(Array.from(output.data));
  }

  console.log("📊 All embeddings complete!");

  const k = Math.ceil(Math.sqrt(requirements.length / 2));
  console.log(`🧩 Clustering into ${k} groups...`);

  const clusters = kMeans(embeddings, k);

  const clustered = {};
  clusters.forEach((cid, i) => {
    if (!clustered[cid]) clustered[cid] = [];
    clustered[cid].push(requirements[i]);
  });

      fs.writeFileSync("jbb2015Clusters.json", JSON.stringify(clustered, null, 2));

    // fs.writeFileSync("formattedClusters.json", JSON.stringify(clustered, null, 2));
  // fs.writeFileSync("clusters.json", JSON.stringify(clustered, null, 2));
  console.log("✅ Done! Clusters saved to clusters.json");
}

main().catch(err => {
  console.error("🚨 Error occurred:", err);
});
