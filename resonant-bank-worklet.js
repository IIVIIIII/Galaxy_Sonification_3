// resonant-bank-worklet.js
// INPUT-driven resonant filter bank fed by PV output.
// Adds tiny dither noise (Option B) so high-Q resonators always have excitation.
// Expects freqs already snapped to PV bin grid (Option D) from main thread.
//
// Uses RBJ bandpass (constant skirt gain, like your earlier version).
// Updates coefficients once per block (render quantum), not per sample.

class BiquadBP_Skirt {
  // RBJ bandpass, constant skirt gain, DF2T
  constructor(sr, freq, Q) {
    this.sr = sr;
    this.z1 = 0;
    this.z2 = 0;
    this.set(freq, Q);
  }

  set(freq, Q) {
    const sr = this.sr;
    const f = Math.max(10, Math.min(freq, sr * 0.49));
    const q = Math.max(0.001, Q);

    const w0 = 2 * Math.PI * (f / sr);
    const cosw0 = Math.cos(w0);
    const sinw0 = Math.sin(w0);

    const alpha = sinw0 / (2 * q);

    // constant skirt gain bandpass
    let b0 = alpha, b1 = 0, b2 = -alpha;
    let a0 = 1 + alpha, a1 = -2 * cosw0, a2 = 1 - alpha;

    // normalize
    b0 /= a0; b1 /= a0; b2 /= a0;
    a1 /= a0; a2 /= a0;

    this.b0 = b0; this.b1 = b1; this.b2 = b2;
    this.a1 = a1; this.a2 = a2;
  }

  process(x) {
    const y = this.b0 * x + this.z1;
    this.z1 = this.b1 * x - this.a1 * y + this.z2;
    this.z2 = this.b2 * x - this.a2 * y;
    return y;
  }

  reset() { this.z1 = 0; this.z2 = 0; }
}

class ResonantBankProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    this.sr = sampleRate;
    this.N = 49;

    // 3 galaxy banks
    this.f0 = new Float32Array(this.N);
    this.f1 = new Float32Array(this.N);
    this.f2 = new Float32Array(this.N);

    this.g0 = new Float32Array(this.N);
    this.g1 = new Float32Array(this.N);
    this.g2 = new Float32Array(this.N);

    // smoothed state
    this.freqNow = new Float32Array(this.N);
    this.gainNow = new Float32Array(this.N);

    // params
    this.Q = 22.0;           // keep narrow if you want
    this.wet = 1.0;
    this.outGain = 0.35;

    // block smoothing (not per-sample)
    this.gainAlpha = 0.985;
    this.freqAlpha = 0.985;

    // coeff update every N blocks
    this.coeffUpdateEvery = 1;
    this._blockCounter = 0;

    // weights
    this.w = [1/3, 1/3, 1/3];

    // filters
    this.filters = Array.from({ length: this.N }, () => new BiquadBP_Skirt(this.sr, 220, this.Q));

    // (B) tiny noise floor
    this.noiseAmp = 0.00035; // start here; 0.0001..0.001 is a good range
    this._rng = 0x12345678;

    // meter (optional)
    this._meterAcc = 0;
    this._meterCount = 0;

    this.ready = false;

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg) return;

      if (msg.type === "setWeights") {
        const w = msg.weights;
        if (w && w.length === 3) {
          const s = w[0] + w[1] + w[2] + 1e-12;
          this.w = [w[0]/s, w[1]/s, w[2]/s];
        }
        return;
      }

      if (msg.type === "setParams") {
        if (Number.isFinite(msg.Q)) {
          this.Q = Math.max(0.5, Math.min(80, Number(msg.Q)));
          for (let i = 0; i < this.N; i++) this.filters[i].set(this.freqNow[i] || 220, this.Q);
        }
        if (Number.isFinite(msg.wet)) this.wet = Math.max(0, Math.min(1, Number(msg.wet)));
        if (Number.isFinite(msg.outGain)) this.outGain = Math.max(0, Number(msg.outGain));
        if (Number.isFinite(msg.noiseAmp)) this.noiseAmp = Math.max(0, Number(msg.noiseAmp));
        if (Number.isFinite(msg.coeffUpdateEvery)) {
          this.coeffUpdateEvery = Math.max(1, Math.min(16, msg.coeffUpdateEvery | 0));
        }
        if (msg.reset === true) {
          for (let i = 0; i < this.N; i++) this.filters[i].reset();
        }
        return;
      }

      if (msg.type === "setSmoothing") {
        if (Number.isFinite(msg.gainAlpha)) this.gainAlpha = Math.max(0, Math.min(0.9999, Number(msg.gainAlpha)));
        if (Number.isFinite(msg.freqAlpha)) this.freqAlpha = Math.max(0, Math.min(0.9999, Number(msg.freqAlpha)));
        return;
      }

      if (msg.type === "setBank") {
        const b0 = msg.bank0, b1 = msg.bank1, b2 = msg.bank2;
        if (!b0 || !b1 || !b2) {
          this.port.postMessage({ type: "error", message: "setBank requires bank0/bank1/bank2" });
          return;
        }

        const F0 = b0.freqs, F1 = b1.freqs, F2 = b2.freqs;
        const G0 = b0.gains, G1 = b1.gains, G2 = b2.gains;

        if (!F0 || !F1 || !F2 || !G0 || !G1 || !G2) {
          this.port.postMessage({ type: "error", message: "Each bank needs freqs and gains arrays" });
          return;
        }

        for (let i = 0; i < this.N; i++) {
          this.f0[i] = Number(F0[i] ?? 220);
          this.f1[i] = Number(F1[i] ?? 220);
          this.f2[i] = Number(F2[i] ?? 220);

          this.g0[i] = Math.max(0, Number(G0[i] ?? 0));
          this.g1[i] = Math.max(0, Number(G1[i] ?? 0));
          this.g2[i] = Math.max(0, Number(G2[i] ?? 0));
        }

        if (!this.ready) {
          for (let i = 0; i < this.N; i++) {
            this.freqNow[i] = this.f0[i];
            this.gainNow[i] = this.g0[i];
            this.filters[i].set(this.freqNow[i], this.Q);
          }
          this.ready = true;
          this.port.postMessage({ type: "ready" });
        }

        return;
      }
    };
  }

  _white() {
    // xorshift32 → [-1,1]
    let x = this._rng | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this._rng = x;
    return ((x >>> 0) / 4294967295) * 2 - 1;
  }

  _updateBlockParams() {
    const w0 = this.w[0], w1 = this.w[1], w2 = this.w[2];
    const gA = this.gainAlpha;
    const fA = this.freqAlpha;

    for (let i = 0; i < this.N; i++) {
      const fT = w0*this.f0[i] + w1*this.f1[i] + w2*this.f2[i];
      const gT = w0*this.g0[i] + w1*this.g1[i] + w2*this.g2[i];

      this.freqNow[i] = fA*this.freqNow[i] + (1 - fA)*fT;
      this.gainNow[i] = gA*this.gainNow[i] + (1 - gA)*gT;
    }

    this._blockCounter++;
    if (this._blockCounter % this.coeffUpdateEvery === 0) {
      for (let i = 0; i < this.N; i++) this.filters[i].set(this.freqNow[i], this.Q);
    }
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    const xIn = input && input[0];
    const yOut = output && output[0];
    if (!yOut) return true;

    if (!xIn || !this.ready) {
      yOut.fill(0);
      return true;
    }

    this._updateBlockParams();

    const wet = this.wet;
    const dry = 1.0 - wet;
    const outGain = this.outGain;
    const noiseAmp = this.noiseAmp;

    for (let n = 0; n < yOut.length; n++) {
      const x = xIn[n];
      const xExcite = x + noiseAmp * this._white(); // (B) tiny broadband excitation

      let ySum = 0;
      for (let i = 0; i < this.N; i++) {
        ySum += this.filters[i].process(xExcite) * this.gainNow[i];
      }

      let y = (dry * x + wet * ySum) * outGain;

      if (!Number.isFinite(y)) y = 0;
      if (y > 1) y = 1;
      if (y < -1) y = -1;
      yOut[n] = y;

      this._meterAcc += y*y;
      this._meterCount++;
    }

    // optional meter ~4x/sec
    if (this._meterCount >= sampleRate / 4) {
      const rms = Math.sqrt(this._meterAcc / this._meterCount);
      this.port.postMessage({ type: "meter", rms });
      this._meterAcc = 0;
      this._meterCount = 0;
    }

    return true;
  }
}

registerProcessor("resonant-bank", ResonantBankProcessor);
