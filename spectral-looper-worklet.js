// spectral-looper-worklet.js
// PV-style 3-way morph with:
//  - fractional analysis position (aPos) + rate
//  - time interpolation of magnitude between t0/t1 (per source)
//  - PV instantaneous frequency estimate per source (from phase advance)
//  - interpolation across sources of mag + trueOmega
//  - persistent synthPhase per bin (smooth, click-free)
//  - Hann + OLA + wsum normalization

function princarg(x) {
  x = (x + Math.PI) % (2 * Math.PI);
  if (x < 0) x += 2 * Math.PI;
  return x - Math.PI;
}

class FFT {
  static fft(re, im, inverse = false) {
    const n = re.length;

    // bit reversal
    for (let i = 0, j = 0; i < n; i++) {
      if (i < j) {
        [re[i], re[j]] = [re[j], re[i]];
        [im[i], im[j]] = [im[j], im[i]];
      }
      let m = n >> 1;
      while (m >= 1 && j >= m) { j -= m; m >>= 1; }
      j += m;
    }

    // stages
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      const sign = inverse ? 1 : -1;
      const step = sign * (2 * Math.PI / size);
      for (let start = 0; start < n; start += size) {
        for (let k = 0; k < half; k++) {
          const ang = step * k;
          const wr = Math.cos(ang);
          const wi = Math.sin(ang);

          const i0 = start + k;
          const i1 = i0 + half;

          const tr = wr * re[i1] - wi * im[i1];
          const ti = wr * im[i1] + wi * re[i1];

          re[i1] = re[i0] - tr;
          im[i1] = im[i0] - ti;
          re[i0] = re[i0] + tr;
          im[i0] = im[i0] + ti;
        }
      }
    }

    if (inverse) {
      const invN = 1 / n;
      for (let i = 0; i < n; i++) { re[i] *= invN; im[i] *= invN; }
    }
  }
}

class PVSpecMorph3 extends AudioWorkletProcessor {
  constructor() {
    super();

    this.ready = false;

    this.bufs = []; // 3 buffers
    this.weights = [1/3, 1/3, 1/3];

    this.nFft = 2048;
    this.hop = 256;
    this.nBins = this.nFft / 2 + 1;

    this.win = null;

    // OLA ring
    this.ola = null;
    this.wsum = null;
    this.olaPos = 0;
    this.readPos = 0;
    this.samplesUntilNextFrame = 0;

    // FFT buffers
    this.re = null;
    this.im = null;

    // PV
    this.omega = null;      // base omega[k] = 2pi*k/nFft
    this.synthPhase = null; // persistent synth phase per bin

    // fractional analysis position in frames
    this.aPos = 0.0;
    this.rate = 1.0;        // frames per hop
    this.outputGain = 1.0;

    this.port.onmessage = (e) => {
      const msg = e.data;

      if (msg?.type === "setWeights") {
        const w = msg.weights;
        if (w && w.length === 3) {
          const s = w[0] + w[1] + w[2] + 1e-12;
          this.weights = [w[0]/s, w[1]/s, w[2]/s];
        }
        return;
      }

      if (msg?.type === "setOutputGain") {
        const g = Number(msg.gain);
        if (Number.isFinite(g)) this.outputGain = g;
        return;
      }

      if (msg?.type === "setRate") {
        const r = Number(msg.rate);
        if (Number.isFinite(r)) this.rate = Math.min(2.0, Math.max(0.25, r));
        return;
      }

      if (msg?.type === "setBuffers") {
        const bufs = msg.bufs;
        if (!bufs || bufs.length !== 3) {
          this.port.postMessage({ type:"error", message:"Expected exactly 3 buffers." });
          return;
        }

        this.bufs = bufs.map(b => ({
          magLin: b.magLin,
          phaseRad: b.phaseRad,
          nFrames: b.nFrames|0,
          nBins: b.nBins|0,
          nFft: b.nFft|0,
          hop: b.hop|0,
        }));

        const b0 = this.bufs[0];
        this.nFft = b0.nFft;
        this.hop = b0.hop;
        this.nBins = b0.nBins;

        for (const b of this.bufs) {
          if (b.nFft !== this.nFft || b.hop !== this.hop || b.nBins !== this.nBins) {
            this.port.postMessage({ type:"error", message:"All specbins must match nFft/hop/nBins." });
            return;
          }
          if (!b.magLin || !b.phaseRad) {
            this.port.postMessage({ type:"error", message:"Missing magLin/phaseRad arrays." });
            return;
          }
          if (b.nFrames < 2) {
            this.port.postMessage({ type:"error", message:"Each specbin needs at least 2 frames." });
            return;
          }
        }

        // Hann
        this.win = new Float32Array(this.nFft);
        for (let i = 0; i < this.nFft; i++) {
          this.win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (this.nFft - 1));
        }

        // OLA buffers
        const olaLen = this.nFft * 4;
        this.ola = new Float32Array(olaLen);
        this.wsum = new Float32Array(olaLen);
        this.olaPos = 0;
        this.readPos = 0;
        this.samplesUntilNextFrame = 0;

        // FFT buffers
        this.re = new Float32Array(this.nFft);
        this.im = new Float32Array(this.nFft);

        // PV base omega
        this.omega = new Float32Array(this.nBins);
        for (let k = 0; k < this.nBins; k++) this.omega[k] = (2 * Math.PI * k) / this.nFft;

        // init synth phase from buffer0 frame0 (keeps things stable)
        this.synthPhase = new Float32Array(this.nBins);
        for (let k = 0; k < this.nBins; k++) this.synthPhase[k] = this.bufs[0].phaseRad[k];

        // reset analysis position
        this.aPos = 0.0;

        this.ready = true;
        this.port.postMessage({ type:"ready", nFft:this.nFft, hop:this.hop, nBins:this.nBins });
        return;
      }
    };
  }

  // For each buffer, keep aPos within [0, T-2] so t1=t0+1 never wraps.
  _wrapPosForT(T) {
    const Tmax = Math.max(2, T|0);
    const span = (Tmax - 1); // valid t0: 0..T-2
    let a = this.aPos % span;
    if (a < 0) a += span;
    return a;
  }

  _synthOneHop() {
    const nFft = this.nFft;
    const nBins = this.nBins;
    const hop = this.hop;
    const omega = this.omega;
    const w = this.weights;

    const b0 = this.bufs[0], b1 = this.bufs[1], b2 = this.bufs[2];

    // fractional time per buffer (keeps boundary safe)
    const a0 = this._wrapPosForT(b0.nFrames);
    const a1 = this._wrapPosForT(b1.nFrames);
    const a2 = this._wrapPosForT(b2.nFrames);

    const t00 = Math.floor(a0), frac0 = a0 - t00, t10 = t00 + 1;
    const t01 = Math.floor(a1), frac1 = a1 - t01, t11 = t01 + 1;
    const t02 = Math.floor(a2), frac2 = a2 - t02, t12 = t02 + 1;

    const base00 = t00 * nBins, base10 = t10 * nBins;
    const base01 = t01 * nBins, base11 = t11 * nBins;
    const base02 = t02 * nBins, base12 = t12 * nBins;

    this.re.fill(0);
    this.im.fill(0);

    // DC + Nyquist: magnitude interpolation only (phase 0)
    {
      const m00 = b0.magLin[base00], m10 = b0.magLin[base10];
      const m01 = b1.magLin[base01], m11 = b1.magLin[base11];
      const m02 = b2.magLin[base02], m12 = b2.magLin[base12];

      const mag0 = m00 + frac0 * (m10 - m00);
      const mag1 = m01 + frac1 * (m11 - m01);
      const mag2 = m02 + frac2 * (m12 - m02);

      this.re[0] = w[0]*mag0 + w[1]*mag1 + w[2]*mag2;
      this.im[0] = 0;
    }
    {
      const k = nBins - 1;

      const m00 = b0.magLin[base00 + k], m10 = b0.magLin[base10 + k];
      const m01 = b1.magLin[base01 + k], m11 = b1.magLin[base11 + k];
      const m02 = b2.magLin[base02 + k], m12 = b2.magLin[base12 + k];

      const mag0 = m00 + frac0 * (m10 - m00);
      const mag1 = m01 + frac1 * (m11 - m01);
      const mag2 = m02 + frac2 * (m12 - m02);

      this.re[k] = w[0]*mag0 + w[1]*mag1 + w[2]*mag2;
      this.im[k] = 0;
    }

    // PV bins
    for (let k = 1; k < nBins - 1; k++) {
      const expAdv = omega[k] * hop;

      // --- magnitudes, time-interpolated within each buffer ---
      const m00 = b0.magLin[base00 + k], m10 = b0.magLin[base10 + k];
      const m01 = b1.magLin[base01 + k], m11 = b1.magLin[base11 + k];
      const m02 = b2.magLin[base02 + k], m12 = b2.magLin[base12 + k];

      const mag0 = m00 + frac0 * (m10 - m00);
      const mag1 = m01 + frac1 * (m11 - m01);
      const mag2 = m02 + frac2 * (m12 - m02);

      // --- phases at t0 and t1 for PV instantaneous frequency ---
      // (we DO NOT time-interpolate phases; PV uses phase differences)
      const p00 = b0.phaseRad[base00 + k], p10 = b0.phaseRad[base10 + k];
      const p01 = b1.phaseRad[base01 + k], p11 = b1.phaseRad[base11 + k];
      const p02 = b2.phaseRad[base02 + k], p12 = b2.phaseRad[base12 + k];

      const dphi0 = princarg((p10 - p00) - expAdv);
      const dphi1 = princarg((p11 - p01) - expAdv);
      const dphi2 = princarg((p12 - p02) - expAdv);

      const trueOmega0 = omega[k] + (dphi0 / hop);
      const trueOmega1 = omega[k] + (dphi1 / hop);
      const trueOmega2 = omega[k] + (dphi2 / hop);

      // --- interpolate across galaxies ---
      const mag = w[0]*mag0 + w[1]*mag1 + w[2]*mag2;
      const trueOmega = w[0]*trueOmega0 + w[1]*trueOmega1 + w[2]*trueOmega2;

      // advance persistent synth phase
      this.synthPhase[k] += trueOmega * hop;

      const ph = this.synthPhase[k];
      const re = mag * Math.cos(ph);
      const im = mag * Math.sin(ph);

      this.re[k] = re;
      this.im[k] = im;

      const km = nFft - k;
      this.re[km] = re;
      this.im[km] = -im;
    }

    // IFFT -> time frame in this.re
    FFT.fft(this.re, this.im, true);

    // OLA + wsum
    const ola = this.ola, wsum = this.wsum, win = this.win;
    const olaLen = ola.length;
    const p = this.olaPos;

    for (let i = 0; i < nFft; i++) {
      const wi = win[i];
      const idx = (p + i) % olaLen;
      ola[idx] += this.re[i] * wi;
      wsum[idx] += wi * wi;
    }

    this.olaPos = (this.olaPos + hop) % olaLen;

    // advance analysis position
    this.aPos += this.rate;
  }

  process(inputs, outputs) {
    const out = outputs[0];
    const ch0 = out[0];

    if (!this.ready) { ch0.fill(0); return true; }

    const eps = 1e-12;
    const gain = this.outputGain;

    for (let i = 0; i < ch0.length; i++) {
      if (this.samplesUntilNextFrame <= 0) {
        this._synthOneHop();
        this.samplesUntilNextFrame += this.hop;
      }

      const y = this.ola[this.readPos];
      const w = this.wsum[this.readPos];

      let v = (y / (w + eps)) * gain;
      if (!Number.isFinite(v)) v = 0;

      ch0[i] = v;

      this.ola[this.readPos] = 0;
      this.wsum[this.readPos] = 0;

      this.readPos = (this.readPos + 1) % this.ola.length;
      this.samplesUntilNextFrame -= 1;
    }

    return true;
  }
}

registerProcessor("spectral-looper", PVSpecMorph3);
