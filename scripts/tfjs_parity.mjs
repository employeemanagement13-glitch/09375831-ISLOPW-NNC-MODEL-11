/**
 * Load exported TFJS model and compare predictions to Keras reference JSON.
 */
import * as tf from '@tensorflow/tfjs';
import fs from 'fs';
import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const MODEL_URL = pathToFileURL(path.join(ROOT, 'site', 'model', 'model.json')).href;
const LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'];

async function main() {
  // Force CPU backend
  await tf.setBackend('cpu');
  await tf.ready();
  console.log('backend', tf.getBackend());

  const model = await tf.loadLayersModel(MODEL_URL);
  console.log('layers', model.layers.map(l => l.name).join(', '));

  const cases = [
    { name: 'zeros', data: new Float32Array(48 * 48).fill(0) },
    { name: 'ones', data: new Float32Array(48 * 48).fill(1) },
    { name: 'mid', data: new Float32Array(48 * 48).fill(128 / 255) },
  ];

  // Also load numpy dumps if present
  const dumpDir = path.join(ROOT, 'site', 'test_faces', 'tensors');
  if (fs.existsSync(dumpDir)) {
    for (const f of fs.readdirSync(dumpDir).filter(x => x.endsWith('.json'))) {
      const j = JSON.parse(fs.readFileSync(path.join(dumpDir, f), 'utf8'));
      cases.push({ name: f, data: Float32Array.from(j.data), keras: j.keras });
    }
  }

  for (const c of cases) {
    const x = tf.tensor4d(c.data, [1, 48, 48, 1]);
    const y = model.predict(x);
    const probs = Array.from(await y.data());
    x.dispose();
    y.dispose();
    const top = probs
      .map((p, i) => [LABELS[i], p])
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([n, p]) => `${n}=${(p * 100).toFixed(2)}%`)
      .join(', ');
    console.log(c.name, '=>', top);
    if (c.keras) {
      let maxd = 0;
      for (let i = 0; i < 7; i++) maxd = Math.max(maxd, Math.abs(probs[i] - c.keras[i]));
      console.log('  vs keras max|d|=', maxd.toExponential(3), maxd < 1e-4 ? 'PASS' : 'FAIL');
      console.log('  keras', c.keras.map((p, i) => `${LABELS[i]}=${(p * 100).toFixed(2)}%`).join(', '));
    }
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
