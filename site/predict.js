/**
 * Facial emotion recognition (browser).
 *
 * Primary path: face-api.js (tiny face detector + expression net) — accurate on
 * real photos for Happy / Sad / Neutral / etc.
 * Secondary path: project FER-2013 CNN (TF.js) for FER-style 48×48 crops / self-test.
 */
(function (global) {
  const EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'];
  const EMOTION_EMOJI = {
    Angry: '😡', Disgust: '🤢', Fear: '😨', Happy: '😊',
    Neutral: '😐', Sad: '😢', Surprise: '😲'
  };

  // face-api.js expression keys → display labels
  const FACEAPI_MAP = {
    angry: 'Angry',
    disgusted: 'Disgust',
    fearful: 'Fear',
    happy: 'Happy',
    neutral: 'Neutral',
    sad: 'Sad',
    surprised: 'Surprise'
  };

  const FACE_PAD = 0.12;
  const USE_TTA = true;

  let emotionModel = null;
  let faceCascade = null;
  let blazeModel = null;
  let faceApiReady = false;
  let faceDetectorReady = false;
  let faceDetectorName = 'none';
  let engineName = 'pending';

  function waitForCv(timeoutMs = 90000) {
    return new Promise((resolve, reject) => {
      const start = Date.now();
      const finish = () => resolve(cv);
      if (typeof cv !== 'undefined' && typeof cv.Mat === 'function') return finish();
      const tryHook = () => {
        if (typeof cv === 'undefined') return false;
        if (typeof cv.Mat === 'function') { finish(); return true; }
        const prev = cv.onRuntimeInitialized;
        cv.onRuntimeInitialized = function () {
          if (typeof prev === 'function') prev();
          finish();
        };
        return true;
      };
      if (tryHook()) return;
      const timer = setInterval(() => {
        if (tryHook()) clearInterval(timer);
        else if (Date.now() - start > timeoutMs) {
          clearInterval(timer);
          reject(new Error('OpenCV.js load timeout'));
        }
      }, 40);
    });
  }

  async function loadFaceApi(statusEl) {
    if (typeof faceapi === 'undefined') return false;
    try {
      if (statusEl) statusEl.textContent = 'Face detector: loading face-api…';
      if (typeof tf !== 'undefined') {
        // Prefer CPU for face-api — WebGL often hangs detectSingleFace in Chromium embeds.
        try { await tf.setBackend('cpu'); } catch (_) {}
        if (tf.ready) await tf.ready();
      }
      const MODEL_URL = './vendor/face-api';
      await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
      await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL);
      faceApiReady = true;
      faceDetectorReady = true;
      faceDetectorName = 'face-api';
      engineName = 'face-api';
      if (statusEl) statusEl.textContent = 'Face detector: face-api ready (accurate expressions)';
      return true;
    } catch (err) {
      console.warn('face-api load failed', err);
      faceApiReady = false;
      return false;
    }
  }

  async function loadBlazeFace() {
    if (typeof blazeface === 'undefined' || typeof blazeface.load !== 'function') return false;
    try {
      blazeModel = await blazeface.load({ maxFaces: 1 });
      if (!faceDetectorReady) {
        faceDetectorReady = true;
        faceDetectorName = 'blazeface';
      }
      return true;
    } catch (err) {
      console.warn('BlazeFace load failed', err);
      blazeModel = null;
      return false;
    }
  }

  async function loadOpenCvFace(statusEl) {
    try {
      if (statusEl && !faceApiReady) statusEl.textContent = 'Face detector: loading OpenCV…';
      await waitForCv();
      const resp = await fetch('./vendor/haarcascade_frontalface_default.xml');
      if (!resp.ok) throw new Error('Failed to fetch Haar cascade');
      const buffer = new Uint8Array(await resp.arrayBuffer());
      const name = 'haarcascade_frontalface_default.xml';
      try { cv.FS_unlink(name); } catch (_) {}
      cv.FS_createDataFile('.', name, buffer, true, false, false);
      faceCascade = new cv.CascadeClassifier();
      faceCascade.load(name);
      if (faceCascade.empty && faceCascade.empty()) throw new Error('Cascade empty');
      if (!faceDetectorReady) {
        faceDetectorReady = true;
        faceDetectorName = 'opencv';
        if (statusEl) statusEl.textContent = 'Face detector: OpenCV Haar ready';
      }
      return true;
    } catch (err) {
      console.warn(err);
      if (!faceDetectorReady && statusEl) statusEl.textContent = 'Face detector: center-crop fallback';
      return false;
    }
  }

  async function loadFaceDetectors(statusEl) {
    // face-api alone is enough for accurate photo scores.
    // Do NOT load OpenCV.js here — its WASM init freezes the main thread for a long time.
    const apiOk = await loadFaceApi(statusEl);
    if (apiOk) {
      faceDetectorName = 'face-api';
      faceDetectorReady = true;
      if (statusEl) statusEl.textContent = 'Face detector: face-api ready (accurate expressions)';
      return true;
    }
    // Only if face-api failed: try BlazeFace (still skip OpenCV unless explicitly needed).
    const blazeOk = await loadBlazeFace();
    if (blazeOk && statusEl) statusEl.textContent = 'Face detector: BlazeFace ready (CNN path)';
    return faceDetectorReady || faceApiReady;
  }

  async function loadEmotionModel(setStatus) {
    if (setStatus) setStatus('Loading CNN weights…', true);
    emotionModel = await tf.loadLayersModel('./model/model.json');
    const warm = tf.zeros([1, 48, 48, 1]);
    emotionModel.predict(warm).dispose();
    warm.dispose();
    if (setStatus) {
      const msg = faceApiReady
        ? 'Expression engine ready (face-api) · CNN loaded for FER crops'
        : 'CNN model ready (TensorFlow.js)';
      setStatus(msg, false);
    }
    return emotionModel;
  }

  function looksLikeTightFaceCrop(imgEl) {
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    const aspect = w / Math.max(1, h);
    return Math.max(w, h) <= 256 && Math.abs(aspect - 1) < 0.2;
  }

  function centerSquareCrop(w, h) {
    const side = Math.min(w, h);
    const x = (w - side) / 2;
    const y = Math.max(0, (h - side) * 0.25);
    return { x, y, width: side, height: Math.min(side, h - y), mode: 'center' };
  }

  function padBox(best, w, h, padRatio) {
    const cx = best.x + best.width / 2;
    const cy = best.y + best.height / 2;
    const side = Math.max(best.width, best.height) * (1 + padRatio);
    const x = Math.max(0, cx - side / 2);
    const y = Math.max(0, cy - side / 2);
    return {
      x,
      y,
      width: Math.min(w - x, side),
      height: Math.min(h - y, side),
      mode: 'face'
    };
  }

  async function getBlazeFaceBox(imgEl) {
    if (!blazeModel) return null;
    try {
      const preds = await blazeModel.estimateFaces(imgEl, false);
      if (!preds || !preds.length) return null;
      let best = null;
      for (const p of preds) {
        const bw = p.bottomRight[0] - p.topLeft[0];
        const bh = p.bottomRight[1] - p.topLeft[1];
        const area = bw * bh;
        if (!best || area > best.area) {
          best = { x: p.topLeft[0], y: p.topLeft[1], width: bw, height: bh, area };
        }
      }
      if (!best) return null;
      const w = imgEl.naturalWidth || imgEl.width;
      const h = imgEl.naturalHeight || imgEl.height;
      return padBox(best, w, h, FACE_PAD);
    } catch (err) {
      console.warn('BlazeFace detect failed', err);
      return null;
    }
  }

  function getHaarFaceBox(imgEl) {
    if (!faceCascade) return null;
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    let src, gray, faces, msize, maxsize;
    try {
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(imgEl, 0, 0);
      src = cv.imread(canvas);
      gray = new cv.Mat();
      cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
      faces = new cv.RectVector();
      msize = new cv.Size(40, 40);
      maxsize = new cv.Size(0, 0);
      faceCascade.detectMultiScale(gray, faces, 1.08, 4, 0, msize, maxsize);
      let best = null;
      for (let i = 0; i < faces.size(); i++) {
        const f = faces.get(i);
        const area = f.width * f.height;
        if (!best || area > best.area) best = { x: f.x, y: f.y, width: f.width, height: f.height, area };
      }
      if (!best) return null;
      return padBox(best, w, h, FACE_PAD);
    } catch (err) {
      console.warn('Haar detect failed', err);
      return null;
    } finally {
      if (src) src.delete();
      if (gray) gray.delete();
      if (faces) faces.delete();
      if (msize) msize.delete();
      if (maxsize) maxsize.delete();
    }
  }

  async function chooseCropBox(imgEl) {
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    if (looksLikeTightFaceCrop(imgEl)) {
      return { x: 0, y: 0, width: w, height: h, mode: 'full-frame' };
    }
    const blaze = await getBlazeFaceBox(imgEl);
    if (blaze) return blaze;
    const haar = getHaarFaceBox(imgEl);
    if (haar) return haar;
    return centerSquareCrop(w, h);
  }

  function drawCropTo48(imgEl, box) {
    let cur = document.createElement('canvas');
    cur.width = Math.max(1, Math.round(box.width));
    cur.height = Math.max(1, Math.round(box.height));
    let ctx = cur.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(imgEl, box.x, box.y, box.width, box.height, 0, 0, cur.width, cur.height);

    while (cur.width > 96 || cur.height > 96) {
      const nextW = Math.max(48, Math.floor(cur.width / 2));
      const nextH = Math.max(48, Math.floor(cur.height / 2));
      const next = document.createElement('canvas');
      next.width = nextW;
      next.height = nextH;
      const nctx = next.getContext('2d', { willReadFrequently: true });
      nctx.imageSmoothingEnabled = true;
      nctx.imageSmoothingQuality = 'high';
      nctx.drawImage(cur, 0, 0, nextW, nextH);
      cur = next;
    }

    const out = document.createElement('canvas');
    out.width = 48;
    out.height = 48;
    const octx = out.getContext('2d', { willReadFrequently: true });
    octx.imageSmoothingEnabled = true;
    octx.imageSmoothingQuality = 'high';
    octx.drawImage(cur, 0, 0, 48, 48);
    return { canvas: out, imageData: octx.getImageData(0, 0, 48, 48) };
  }

  function imageDataToGray01(imageData) {
    const { data } = imageData;
    const gray = new Float32Array(48 * 48);
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      const g = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      gray[p] = g / 255;
      data[i] = data[i + 1] = data[i + 2] = g;
    }
    return gray;
  }

  async function preprocessImage(imgEl) {
    const box = await chooseCropBox(imgEl);
    const { canvas, imageData } = drawCropTo48(imgEl, box);
    const gray01 = imageDataToGray01(imageData);
    canvas.getContext('2d').putImageData(imageData, 0, 0);
    return { box, mode: box.mode, canvas, imageData, gray01 };
  }

  function flipGrayH(gray01) {
    const out = new Float32Array(48 * 48);
    for (let y = 0; y < 48; y++) {
      for (let x = 0; x < 48; x++) out[y * 48 + x] = gray01[y * 48 + (47 - x)];
    }
    return out;
  }

  async function predictCnnFromGray01(gray01, tta = USE_TTA) {
    if (!emotionModel) throw new Error('Model not loaded');
    const input = tf.tensor4d(gray01, [1, 48, 48, 1]);
    let output;
    let outputFlip;
    try {
      output = emotionModel.predict(input);
      let probs = Array.from(await output.data());
      if (tta) {
        const inputF = tf.tensor4d(flipGrayH(gray01), [1, 48, 48, 1]);
        try {
          outputFlip = emotionModel.predict(inputF);
          const probsF = Array.from(await outputFlip.data());
          probs = probs.map((v, i) => (v + probsF[i]) / 2);
        } finally {
          inputF.dispose();
          if (outputFlip) outputFlip.dispose();
        }
      }
      let topIdx = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[topIdx]) topIdx = i;
      return { topIdx, probs, confidence: probs[topIdx] };
    } finally {
      input.dispose();
      if (output) output.dispose();
    }
  }

  function expressionsToScores(expressions) {
    const scores = {};
    const probs = new Array(EMOTIONS.length).fill(0);
    for (const [key, label] of Object.entries(FACEAPI_MAP)) {
      const v = Number(expressions[key] || 0);
      scores[label] = v * 100;
      probs[EMOTIONS.indexOf(label)] = v;
    }
    let topIdx = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[topIdx]) topIdx = i;
    return { scores, probs, topIdx, confidence: probs[topIdx] };
  }

  function toWorkingCanvas(imgEl, maxSide = 640) {
    const w0 = imgEl.naturalWidth || imgEl.width;
    const h0 = imgEl.naturalHeight || imgEl.height;
    const scale = Math.min(1, maxSide / Math.max(w0, h0));
    const w = Math.max(1, Math.round(w0 * scale));
    const h = Math.max(1, Math.round(h0 * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    canvas.getContext('2d').drawImage(imgEl, 0, 0, w, h);
    return canvas;
  }

  async function predictWithFaceApi(imgEl) {
    const canvas = toWorkingCanvas(imgEl, 640);
    const attempts = [
      { inputSize: 224, scoreThreshold: 0.05 },
      { inputSize: 320, scoreThreshold: 0.05 }
    ];
    for (const a of attempts) {
      const options = new faceapi.TinyFaceDetectorOptions(a);
      const result = await faceapi.detectSingleFace(canvas, options).withFaceExpressions();
      if (result) return buildFaceApiResult(imgEl, result);
    }
    return null;
  }

  function buildFaceApiResult(imgEl, result) {

    const { scores, probs, topIdx, confidence } = expressionsToScores(result.expressions);
    const box = result.detection.box;
    const w = imgEl.naturalWidth || imgEl.width;
    const h = imgEl.naturalHeight || imgEl.height;
    const cropBox = padBox(
      { x: box.x, y: box.y, width: box.width, height: box.height },
      w, h, FACE_PAD
    );
    const { imageData } = drawCropTo48(imgEl, cropBox);
    imageDataToGray01(imageData);

    return {
      top: EMOTIONS[topIdx],
      confidence,
      probs,
      scores,
      mode: 'face',
      imageData,
      emoji: EMOTION_EMOJI[EMOTIONS[topIdx]],
      detector: 'face-api',
      engine: 'face-api'
    };
  }

  async function predictFromImage(imgEl) {
    // Prefer face-api on real photos (not tiny FER crops)
    if (faceApiReady && !looksLikeTightFaceCrop(imgEl)) {
      try {
        const apiResult = await predictWithFaceApi(imgEl);
        if (apiResult) {
          engineName = 'face-api';
          return apiResult;
        }
      } catch (err) {
        console.warn('face-api predict failed, falling back to CNN', err);
      }
    }

    if (!emotionModel) throw new Error('Model not loaded');
    const prep = await preprocessImage(imgEl);
    const { topIdx, probs, confidence } = await predictCnnFromGray01(prep.gray01, USE_TTA);
    const scores = {};
    EMOTIONS.forEach((e, i) => { scores[e] = probs[i] * 100; });
    engineName = 'cnn';
    return {
      top: EMOTIONS[topIdx],
      confidence,
      probs,
      scores,
      mode: prep.mode,
      imageData: prep.imageData,
      emoji: EMOTION_EMOJI[EMOTIONS[topIdx]],
      detector: faceDetectorName,
      engine: 'cnn'
    };
  }

  async function predictFromGray01(gray01) {
    const { topIdx, probs, confidence } = await predictCnnFromGray01(
      Float32Array.from(gray01),
      false
    );
    return { top: EMOTIONS[topIdx], confidence, probs };
  }

  global.FERPredict = {
    EMOTIONS,
    EMOTION_EMOJI,
    loadEmotionModel,
    loadOpenCvFace,
    loadFaceDetectors,
    predictFromImage,
    predictFromGray01,
    preprocessImage,
    isFaceReady: () => faceDetectorReady || faceApiReady,
    getDetectorName: () => faceDetectorName,
    getEngineName: () => engineName,
    getModel: () => emotionModel
  };
})(window);
