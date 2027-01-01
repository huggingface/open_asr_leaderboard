// One tiny-eco reader for run_eval.py: reads clips from stdin, writes one line of JSON per clip.
// A clip is a uint32 sample count (little-endian) followed by that many float32 samples, 16 kHz mono.
//   node worker.mjs READER_DIR MODEL_DIR
import { createRequire } from "node:module";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [readerDir, modelDir] = process.argv.slice(2).map((folder) => path.resolve(folder));
const answer = (value) => process.stdout.write(JSON.stringify(value) + "\n");
console.log = console.error;   // stdout carries the answers only

const require = createRequire(path.join(readerDir, "package.json"));
const ort = await import(pathToFileURL(require.resolve("onnxruntime-web")).href);
const { open } = await import(pathToFileURL(path.join(readerDir, "js", "tiny-eco.mjs")).href);
const eco = await open(modelDir, ort);   // the release's own settings: FP16 encoder, word-context table, one thread
answer({ ready: true, params: eco.card.params });

let buffer = Buffer.alloc(0), busy = false;
async function drain() {
  if (busy) return;
  busy = true;
  while (buffer.length >= 4) {
    const bytes = 4 * buffer.readUInt32LE(0);
    if (buffer.length < 4 + bytes) break;
    const wave = new Float32Array(bytes / 4);
    Buffer.from(wave.buffer).set(buffer.subarray(4, 4 + bytes));
    buffer = buffer.subarray(4 + bytes);
    try {
      answer({ text: wave.length ? await eco.transcribe(wave) : "" });
    } catch (error) {
      answer({ error: String(error?.message ?? error) });
    }
  }
  busy = false;
}
process.stdin.on("data", (part) => { buffer = buffer.length ? Buffer.concat([buffer, part]) : part; drain(); });
process.stdin.on("end", async () => { while (busy) await new Promise((done) => setTimeout(done, 5)); await eco.close(); process.exit(0); });
